"""Parity tests for the Molly Query derived fields (MQ-02).

Each expression is evaluated on SQLite against fixture rows and held equal to
what the app produces for the same rows: the driver and vehicle list endpoints,
``document_names.entity_names``, and the compliance scan's day count. Every
expression also has to compile on the PostgreSQL dialect, where production runs.
All names are made up.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
import sqlalchemy as sa
from fleetmule_core.models.carrier import Alert, AlertSeverity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation, ViolationType
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.document_names import entity_names
from src.services.molly_query.derived import DERIVED
from src.services.molly_query.derived.compliance import violation_fields
from tests.conftest import give_carrier_access

TABLES: dict[str, Any] = {
    "drivers": Driver,
    "candidates": Driver,
    "vehicles": Vehicle,
    "documents": EntityDocument,
    "alerts": Alert,
    "inspections": FmcsaInspection,
    "violations": FmcsaViolation,
}

# Fields the engine would never let Molly read; the derived layer must not
# introduce one by another name.
FORBIDDEN_NAME_PARTS = ("birth", "dob", "age", "ssn")


def _now() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime | str) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


async def _evaluate(
    db: AsyncSession, entity: str, names: list[str] | None = None
) -> dict[int, dict[str, Any]]:
    """Every derived field of ``entity`` for every row, keyed by row id."""
    table = TABLES[entity].__table__.alias("t")
    fields = [f for f in DERIVED[entity] if names is None or f.name in names]
    stmt = sa.select(table.c.id, *[f.expression(table).label(f.name) for f in fields])
    rows = (await db.execute(stmt)).mappings().all()
    return {row["id"]: dict(row) for row in rows}


# ---------------------------------------------------------------------------
# Compilation and shape
# ---------------------------------------------------------------------------


class TestDerivedCompile:
    def test_every_expression_compiles_on_postgres_in_every_clause(self):
        pg = postgresql.dialect()
        for entity, fields in DERIVED.items():
            table = TABLES[entity].__table__.alias("t")
            for field in fields:
                expr = field.expression(table)
                for stmt in (
                    sa.select(expr),
                    sa.select(table.c.id).where(expr.isnot(None)),
                    sa.select(table.c.id).order_by(expr),
                    sa.select(expr, sa.func.count()).group_by(expr),
                ):
                    sql = str(stmt.compile(dialect=pg))
                    assert sql, f"{entity}.{field.name}"

    def test_postgres_uses_utc_date_math(self):
        table = Driver.__table__.alias("t")
        by_name = {f.name: f for f in DERIVED["drivers"]}
        sql = str(
            sa.select(by_name["days_until_medical_expiry"].expression(table)).compile(
                dialect=postgresql.dialect()
            )
        )
        assert "AT TIME ZONE 'UTC'" in sql
        assert "julianday" not in sql

    def test_names_are_unique_typed_and_free_of_birth_data(self):
        for entity, fields in DERIVED.items():
            names = [f.name for f in fields]
            assert len(names) == len(set(names)), entity
            for field in fields:
                assert not any(p in field.name for p in FORBIDDEN_NAME_PARTS), (
                    f"{entity}.{field.name}"
                )
                if field.type == "enum":
                    assert field.enum_values, f"{entity}.{field.name}"

    def test_minimum_set_is_present(self):
        wanted = {
            "drivers": {
                "full_name",
                "cdl_expiry",
                "medical_card_expiry",
                "days_until_cdl_expiry",
                "days_until_medical_expiry",
                "current_vehicle_unit",
                "medical_card_status",
                "years_of_service",
            },
            "vehicles": {"current_driver_name"},
            "documents": {
                "document_type_name",
                "owner_name",
                "days_until_expiry",
                "is_expired",
            },
        }
        for entity, names in wanted.items():
            assert names <= {f.name for f in DERIVED[entity]}, entity

    def test_only_the_vehicle_owner_field_needs_an_extra_permission(self):
        gated = {
            (entity, f.name): f.requires_permission
            for entity, fields in DERIVED.items()
            for f in fields
            if f.requires_permission
        }
        assert gated == {("documents", "owner_unit_number"): "fleet.view"}


# ---------------------------------------------------------------------------
# Drivers: parity with GET /carriers/{id}/drivers/
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str, name: str = "Derived Test Co"):
    carrier = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _driver(db: AsyncSession, carrier: Client, first: str, last: str, **kw):
    driver = Driver(
        client_id=carrier.id,
        first_name=first,
        last_name=last,
        driver_type="company",
        status=kw.pop("status", DriverStatus.active),
        **kw,
    )
    await driver.save(db)
    return driver


async def _vehicle(db: AsyncSession, carrier: Client, unit: str, **kw):
    vehicle = Vehicle(client_id=carrier.id, unit_number=unit, **kw)
    await vehicle.save(db)
    return vehicle


async def _assign(
    db: AsyncSession,
    carrier: Client,
    vehicle: Vehicle,
    driver: Driver,
    role: AssignmentRole,
    status: AssignmentStatus = AssignmentStatus.active,
):
    row = VehicleAssignment(
        client_id=carrier.id,
        vehicle_id=vehicle.id,
        driver_id=driver.id,
        role=role,
        status=status,
    )
    await row.save(db)
    return row


async def _doc(
    db: AsyncSession,
    carrier: Client,
    entity_type: EntityType,
    entity_id: int | None,
    document_type: str,
    expiry: datetime | None,
    status: DocumentStatus = DocumentStatus.pending_review,
):
    doc = EntityDocument(
        client_id=carrier.id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type=document_type,
        expiry_date=expiry,
        status=status,
    )
    await doc.save(db)
    return doc


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


@pytest.fixture
async def roster(db: AsyncSession, admin_user: User):
    """A carrier with four drivers covering the CDL fallback and null cases."""
    now = _now()
    carrier = await _carrier(db, "7710001")
    await give_carrier_access(db, admin_user, carrier)
    today = now.date()

    # Ann: own license expiry, a pending medical card, primary on T-100 and
    # co-driver on T-200 (the primary truck wins), hired a little over 3 years ago.
    ann = await _driver(
        db,
        carrier,
        "Ann",
        "Alpha",
        license_expiry=now + timedelta(days=45, hours=12),
        date_of_hire=now - timedelta(days=3 * 365 + 60),
    )
    # Ben: no license expiry, so the CDL document supplies it (a rejected copy
    # with a later date is ignored); his medical card is expired and a later
    # rejected one is ignored; co-driver on T-200, an ended seat on T-100.
    ben = await _driver(db, carrier, "Ben", "Bravo")
    # Cy: nothing on file at all.
    cy = await _driver(db, carrier, "Cy", "Charlie")
    # Dee: the record's own license expiry beats a CDL document; the medical
    # type is matched case-insensitively with stray whitespace.
    dee = await _driver(
        db,
        carrier,
        "Dee",
        "Delta",
        license_expiry=now + timedelta(days=10, hours=6),
        date_of_hire=now - timedelta(days=10),
    )

    t100 = await _vehicle(db, carrier, "T-100")
    t200 = await _vehicle(db, carrier, "T-200")
    await _assign(db, carrier, t200, ann, AssignmentRole.co_driver)
    await _assign(db, carrier, t100, ann, AssignmentRole.primary)
    await _assign(db, carrier, t200, ben, AssignmentRole.primary)
    await _assign(
        db, carrier, t100, ben, AssignmentRole.co_driver, AssignmentStatus.ended
    )

    await _doc(
        db,
        carrier,
        EntityType.driver,
        ann.id,
        "Medical card",
        _midnight(today + timedelta(days=10)),
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        ben.id,
        "CDL Front",
        now + timedelta(days=200, hours=6),
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        ben.id,
        "CDL Back",
        now + timedelta(days=100, hours=6),
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        ben.id,
        "CDL",
        now + timedelta(days=400, hours=6),
        DocumentStatus.rejected,
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        ben.id,
        "Medical Card",
        _midnight(today - timedelta(days=5)),
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        ben.id,
        "Medical Card",
        _midnight(today + timedelta(days=300)),
        DocumentStatus.rejected,
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        dee.id,
        "CDL Front",
        now + timedelta(days=300, hours=6),
    )
    await _doc(
        db,
        carrier,
        EntityType.driver,
        dee.id,
        "  MEDICAL card ",
        _midnight(today + timedelta(days=90)),
    )
    await db.flush()
    return {
        "carrier": carrier,
        "ann": ann,
        "ben": ben,
        "cy": cy,
        "dee": dee,
        "t100": t100,
        "t200": t200,
    }


class TestDriverParity:
    async def _list(self, client: AsyncClient, token: str, carrier: Client):
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/?size=100",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        return {item["id"]: item for item in resp.json()["items"]}

    async def test_matches_the_driver_list_for_every_driver(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, roster
    ):
        listed = await self._list(client, admin_token, roster["carrier"])
        derived = await _evaluate(db, "drivers")
        assert set(listed) == {roster[k].id for k in ("ann", "ben", "cy", "dee")}

        for driver_id, item in listed.items():
            got = derived[driver_id]
            assert got["full_name"] == f"{item['first_name']} {item['last_name']}"

            # Medical card: the date and status the list shows.
            medical = item["dot_medical_expiration"]
            assert got["medical_card_expiry"] == (
                date.fromisoformat(medical) if medical else None
            )
            assert got["medical_card_status"] == item["medical_card_status"]

            # CDL: license_expiry with the document fallback, as the list fills it.
            license_expiry = item["license_expiry"]
            assert got["cdl_expiry"] == (
                _as_utc(license_expiry).date() if license_expiry else None
            )

            # Current truck.
            assert got["current_vehicle_unit"] == item["current_vehicle_unit_number"]
            assert got["current_vehicle_role"] == item["current_vehicle_role"]

    async def test_cdl_fallback_prefers_the_record_then_non_rejected_documents(
        self, db: AsyncSession, roster
    ):
        derived = await _evaluate(db, "drivers")
        now = _now()
        ann, ben, cy, dee = (roster[k].id for k in ("ann", "ben", "cy", "dee"))

        assert derived[ann]["cdl_expiry"] == (now + timedelta(days=45, hours=12)).date()
        # Ben: the later of his two live CDL slots; the rejected copy is ignored.
        assert derived[ben]["cdl_expiry"] == (now + timedelta(days=200, hours=6)).date()
        assert derived[cy]["cdl_expiry"] is None
        assert derived[cy]["days_until_cdl_expiry"] is None
        # Dee: the record's own date wins over the 300-day document.
        assert derived[dee]["cdl_expiry"] == (now + timedelta(days=10, hours=6)).date()

    async def test_days_until_cdl_expiry_is_the_compliance_scan_count(
        self, db: AsyncSession, roster
    ):
        derived = await _evaluate(db, "drivers")
        now = _now()
        for key, expiry in (
            ("ann", now + timedelta(days=45, hours=12)),
            ("ben", now + timedelta(days=200, hours=6)),
            ("dee", now + timedelta(days=10, hours=6)),
        ):
            # compliance_service._check_cdl_expiry: (expiry - now).days
            assert (
                derived[roster[key].id]["days_until_cdl_expiry"]
                == (expiry - _now()).days
            )

    async def test_days_until_medical_matches_the_list_status_rule(
        self, db: AsyncSession, roster
    ):
        derived = await _evaluate(db, "drivers")
        today = _now().date()
        # schemas.driver_list._derive_medical_card_status: (expiry - today).days
        assert derived[roster["ann"].id]["days_until_medical_expiry"] == 10
        assert derived[roster["ann"].id]["medical_card_status"] == "expiring_soon"
        assert derived[roster["ben"].id]["days_until_medical_expiry"] == -5
        assert derived[roster["ben"].id]["medical_card_status"] == "expired"
        assert derived[roster["dee"].id]["days_until_medical_expiry"] == 90
        assert derived[roster["dee"].id]["medical_card_status"] == "valid"
        assert derived[roster["cy"].id]["days_until_medical_expiry"] is None
        assert derived[roster["cy"].id]["medical_card_status"] is None
        assert derived[roster["dee"].id]["medical_card_expiry"] == today + timedelta(
            days=90
        )

    async def test_medical_status_boundaries_follow_the_30_day_window(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, "7710002")
        today = _now().date()
        expected = {0: "expiring_soon", 30: "expiring_soon", 31: "valid", -1: "expired"}
        ids = {}
        for offset in expected:
            driver = await _driver(db, carrier, f"Edge{offset + 5}", "Case")
            await _doc(
                db,
                carrier,
                EntityType.driver,
                driver.id,
                "Medical card",
                _midnight(today + timedelta(days=offset)),
            )
            ids[offset] = driver.id
        derived = await _evaluate(db, "drivers", ["medical_card_status"])
        from src.schemas.driver_list import _derive_medical_card_status

        for offset, status in expected.items():
            assert derived[ids[offset]]["medical_card_status"] == status
            assert status == _derive_medical_card_status(today + timedelta(days=offset))

    async def test_years_of_service_counts_whole_years_from_the_hire_date(
        self, db: AsyncSession, roster
    ):
        derived = await _evaluate(db, "drivers")
        assert derived[roster["ann"].id]["years_of_service"] == 3
        assert derived[roster["dee"].id]["years_of_service"] == 0
        assert derived[roster["cy"].id]["years_of_service"] is None

    async def test_candidates_share_the_driver_name_rule(
        self, db: AsyncSession, roster
    ):
        derived = await _evaluate(db, "candidates")
        assert derived[roster["ann"].id]["full_name"] == "Ann Alpha"
        assert {f.name for f in DERIVED["candidates"]} == {"full_name"}


# ---------------------------------------------------------------------------
# Vehicles: parity with GET /carriers/{id}/vehicles/
# ---------------------------------------------------------------------------


class TestVehicleParity:
    async def test_current_driver_matches_the_vehicle_list(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, roster
    ):
        now = _now()
        roster["t100"].registration_expiry = now + timedelta(days=20, hours=6)
        roster["t100"].inspection_expiry = now - timedelta(days=3, hours=6)
        db.add(roster["t100"])
        await db.flush()

        resp = await client.get(
            f"/api/v1/carriers/{roster['carrier'].id}/vehicles/?size=100",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        listed = {item["id"]: item for item in resp.json()["items"]}
        derived = await _evaluate(db, "vehicles")
        assert set(derived) == set(listed) == {roster["t100"].id, roster["t200"].id}

        for vehicle_id, item in listed.items():
            current = item["current_driver"]
            co = item["co_driver"]
            assert derived[vehicle_id]["current_driver_name"] == (
                f"{current['first_name']} {current['last_name']}" if current else None
            )
            assert derived[vehicle_id]["co_driver_name"] == (
                f"{co['first_name']} {co['last_name']}" if co else None
            )

        # T-100: Ann primary (Ben's seat ended). T-200: Ben primary, Ann co-driver.
        assert derived[roster["t100"].id]["current_driver_name"] == "Ann Alpha"
        assert derived[roster["t100"].id]["co_driver_name"] is None
        assert derived[roster["t200"].id]["current_driver_name"] == "Ben Bravo"
        assert derived[roster["t200"].id]["co_driver_name"] == "Ann Alpha"

        t100 = derived[roster["t100"].id]
        # compliance scan count: (expiry - now).days on the stored values
        assert (
            t100["days_until_registration_expiry"]
            == (_as_utc(roster["t100"].registration_expiry) - _now()).days
        )
        assert (
            t100["days_until_inspection_expiry"]
            == (_as_utc(roster["t100"].inspection_expiry) - _now()).days
        )
        assert t100["days_until_inspection_expiry"] == -4
        assert derived[roster["t200"].id]["days_until_registration_expiry"] is None


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


class TestDocumentParity:
    async def test_owner_names_match_the_document_names_service(
        self, db: AsyncSession, admin_user: User, roster
    ):
        carrier = roster["carrier"]
        await _doc(db, carrier, EntityType.carrier, carrier.id, "W-9", None)
        await _doc(db, carrier, EntityType.vehicle, roster["t100"].id, "Cab card", None)
        await _doc(db, carrier, EntityType.inspection, 9999, "Report", None)
        await _doc(db, carrier, EntityType.driver, None, "Unlinked", None)
        # A row pointing at another carrier's driver reads as nameless.
        other = await _carrier(db, "7710003", "Other Co")
        stranger = await _driver(db, other, "Zed", "Zulu")
        await _doc(db, carrier, EntityType.driver, stranger.id, "Strange", None)
        await db.flush()

        docs = (
            (
                await db.execute(
                    sa.select(EntityDocument).where(
                        EntityDocument.client_id == carrier.id
                    )
                )
            )
            .scalars()
            .all()
        )
        derived = await _evaluate(db, "documents")
        by_type = {
            entity_type: await entity_names(
                db,
                carrier,
                admin_user,
                entity_type,
                sorted(
                    {
                        d.entity_id
                        for d in docs
                        if d.entity_type == entity_type and d.entity_id
                    }
                ),
            )
            for entity_type in (
                EntityType.driver,
                EntityType.carrier,
                EntityType.vehicle,
            )
        }
        for doc in docs:
            got = derived[doc.id]
            app_name = by_type.get(doc.entity_type, {}).get(doc.entity_id)
            if doc.entity_type == EntityType.vehicle:
                assert got["owner_name"] is None
                assert got["owner_unit_number"] == app_name == "T-100"
            else:
                assert got["owner_name"] == app_name, doc.document_type
                assert got["owner_unit_number"] is None
            assert got["document_type_name"] == doc.document_type.strip()

    async def test_expiry_count_and_flag_follow_the_compliance_rule(
        self, db: AsyncSession, roster
    ):
        carrier = roster["carrier"]
        now = _now()
        future = await _doc(
            db,
            carrier,
            EntityType.driver,
            roster["ann"].id,
            "Policy",
            now + timedelta(days=12, hours=6),
        )
        past = await _doc(
            db,
            carrier,
            EntityType.driver,
            roster["ann"].id,
            "Old",
            now - timedelta(days=2, hours=6),
        )
        marked = await _doc(
            db,
            carrier,
            EntityType.driver,
            roster["ann"].id,
            "Marked",
            None,
            DocumentStatus.expired,
        )
        undated = await _doc(
            db, carrier, EntityType.driver, roster["ann"].id, "Undated", None
        )
        derived = await _evaluate(db, "documents")

        assert (
            derived[future.id]["days_until_expiry"]
            == (future.expiry_date.replace(tzinfo=UTC) - _now()).days
            == 12
        )
        assert derived[future.id]["is_expired"] is False
        # _expire_document_if_due: expired once expiry < now.
        assert derived[past.id]["days_until_expiry"] == -3
        assert derived[past.id]["is_expired"] is True
        assert derived[marked.id]["days_until_expiry"] is None
        assert derived[marked.id]["is_expired"] is True
        assert derived[undated.id]["days_until_expiry"] is None
        assert derived[undated.id]["is_expired"] is False


# ---------------------------------------------------------------------------
# Alerts, inspections, violations
# ---------------------------------------------------------------------------


class TestComplianceFields:
    async def test_alert_days_until_due(self, db: AsyncSession, roster):
        carrier = roster["carrier"]
        now = _now()
        due = Alert(
            client_id=carrier.id,
            severity=AlertSeverity.warning,
            category="cdl",
            title="CDL Expiring",
            message="m",
            due_date=now + timedelta(days=7, hours=6),
        )
        late = Alert(
            client_id=carrier.id,
            category="doc:Medical Card",
            title="Expired",
            message="m",
            due_date=now - timedelta(days=1, hours=6),
        )
        open_ended = Alert(client_id=carrier.id, category="x", title="t", message="m")
        for alert in (due, late, open_ended):
            await alert.save(db)
        derived = await _evaluate(db, "alerts")
        assert derived[due.id]["days_until_due"] == 7
        assert derived[late.id]["days_until_due"] == -2
        assert derived[open_ended.id]["days_until_due"] is None

    async def test_inspection_and_violation_labels(self, db: AsyncSession, roster):
        carrier = roster["carrier"]
        linked = FmcsaInspection(
            client_id=carrier.id,
            carrier_usdot="7710001",
            report_number="RPT-1",
            inspection_date=date(2026, 3, 4),
            driver_id=roster["ann"].id,
            vehicle_id=roster["t100"].id,
        )
        loose = FmcsaInspection(
            client_id=carrier.id,
            carrier_usdot="7710001",
            report_number="RPT-2",
            inspection_date=date(2026, 3, 5),
        )
        for insp in (linked, loose):
            await insp.save(db)
        violation = FmcsaViolation(
            inspection_id=linked.id,
            violation_code="392.2",
            violation_type=ViolationType.driver,
        )
        await violation.save(db)

        insp = await _evaluate(db, "inspections")
        assert insp[linked.id]["driver_name"] == "Ann Alpha"
        assert insp[linked.id]["vehicle_unit_number"] == "T-100"
        assert insp[loose.id]["driver_name"] is None
        assert insp[loose.id]["vehicle_unit_number"] is None

        viol = await _evaluate(db, "violations")
        assert viol[violation.id]["inspection_report_number"] == "RPT-1"
        assert viol[violation.id]["inspection_date"] == date(2026, 3, 4)
        assert {f.name for f in violation_fields()} == {
            "inspection_date",
            "inspection_report_number",
        }
