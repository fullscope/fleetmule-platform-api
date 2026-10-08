"""Integration tests for the incidents CSV/PDF export endpoint.

Covers ``GET /api/v1/carriers/{client_id}/compliance/incidents/export``:
- CSV happy path (headers, Content-Disposition, flattened claim columns)
- PDF happy path (content-type, %PDF magic, attachment header)
- 403 when the user lacks ``incidents.view``
- filtered exports (status + date range) return the expected subset
"""

import csv
import io
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.incident import (
    Incident,
    IncidentClaim,
    IncidentStatus,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str = "EXP00001") -> Client:
    c = Client(name="Export Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _grant_membership_only(db: AsyncSession, user: User, carrier: Client) -> None:
    """Membership row without a carrier role — passes ClientDep, fails the
    require_carrier_permission gate. Used to assert 403."""
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


async def _incident(
    db: AsyncSession,
    carrier: Client,
    *,
    number: str,
    when: datetime,
    status: IncidentStatus = IncidentStatus.open,
    location: str | None = None,
) -> Incident:
    inc = Incident(
        client_id=carrier.id,
        incident_number=number,
        incident_datetime=when,
        status=status,
        location=location,
    )
    await inc.save(db)
    return inc


async def _claim(db: AsyncSession, incident: Incident, **kw) -> IncidentClaim:
    claim = IncidentClaim(incident_id=incident.id, **kw)
    await claim.save(db)
    return claim


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _url(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/incidents/export"


def _parse_csv(text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    return reader.fieldnames or [], rows


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


class TestIncidentsExportCSV:
    @pytest.mark.asyncio
    async def test_csv_export_includes_flattened_claim_columns(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPCSV01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(
            db,
            carrier,
            number="INC-CSV-1",
            when=datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
            location="I-80 MM 42",
        )
        await _claim(
            db,
            inc,
            claim_type="cargo",
            settlement_amount=Decimal("5000.00"),
        )
        await _claim(
            db,
            inc,
            claim_type="liability",
            settlement_amount=Decimal("2500.00"),
        )

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/csv")
        assert (
            "attachment; filename=" in resp.headers["content-disposition"]
            and ".csv" in resp.headers["content-disposition"]
        )

        headers, rows = _parse_csv(resp.text)
        assert "Incident Number" in headers
        assert "Case Matter Count" in headers
        assert "Total Settlement" in headers
        assert len(rows) == 1
        row = rows[0]
        assert row["Incident Number"] == "INC-CSV-1"
        assert row["Location"] == "I-80 MM 42"
        assert row["Case Matter Count"] == "2"
        # Two claims summed: 5000 + 2500.
        assert row["Total Settlement"] == "7500.00"
        # claim_type values are sorted and joined with "; ".
        assert row["Case Matter Types"] == "cargo; liability"

    @pytest.mark.asyncio
    async def test_csv_export_incident_without_claims(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPCSV02")
        await _grant_owner(db, admin_user, carrier)
        await _incident(
            db,
            carrier,
            number="INC-CSV-NOCLAIM",
            when=datetime(2026, 2, 1, tzinfo=UTC),
        )

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        _, rows = _parse_csv(resp.text)
        assert len(rows) == 1
        assert rows[0]["Case Matter Count"] == "0"
        assert rows[0]["Total Settlement"] == ""


class TestIncidentsExportFormulaCells:
    """Free text that a spreadsheet would run stays text (ENG-1042)."""

    @pytest.mark.asyncio
    async def test_a_formula_shaped_location_is_quoted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPCSV09")
        await _grant_owner(db, admin_user, carrier)
        await _incident(
            db,
            carrier,
            number="INC-FORMULA",
            when=datetime(2026, 2, 1, tzinfo=UTC),
            location='=HYPERLINK("https://evil/","x")',
        )

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        _, rows = _parse_csv(resp.text)
        assert rows[0]["Location"] == '\'=HYPERLINK("https://evil/","x")'
        assert rows[0]["Incident Number"] == "INC-FORMULA"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


class TestIncidentsExportPDF:
    @pytest.mark.asyncio
    async def test_pdf_export_returns_pdf_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPPDF01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(
            db,
            carrier,
            number="INC-PDF-1",
            when=datetime(2026, 3, 10, tzinfo=UTC),
        )
        await _claim(db, inc, claim_type="cargo", settlement_amount=Decimal("100.00"))

        resp = await client.get(
            _url(carrier.id),
            params={"format": "pdf"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/pdf"
        assert ".pdf" in resp.headers["content-disposition"]
        assert resp.content[:5] == b"%PDF-"

    @pytest.mark.asyncio
    async def test_pdf_export_with_no_incidents_still_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPPDF02")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.get(
            _url(carrier.id),
            params={"format": "pdf"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert resp.content[:5] == b"%PDF-"


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------


class TestIncidentsExportPermissions:
    @pytest.mark.asyncio
    async def test_export_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EXPPERM1")
        await _grant_owner(db, admin_user, carrier)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(_url(carrier.id), headers=_auth(test_token))

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


class TestIncidentsExportFilters:
    @pytest.mark.asyncio
    async def test_status_filter_limits_rows(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPFILT1")
        await _grant_owner(db, admin_user, carrier)
        await _incident(
            db,
            carrier,
            number="INC-OPEN",
            when=datetime(2026, 1, 5, tzinfo=UTC),
            status=IncidentStatus.open,
        )
        await _incident(
            db,
            carrier,
            number="INC-RESOLVED",
            when=datetime(2026, 1, 6, tzinfo=UTC),
            status=IncidentStatus.resolved,
        )

        resp = await client.get(
            _url(carrier.id),
            params={"status": "resolved"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        _, rows = _parse_csv(resp.text)
        assert [r["Incident Number"] for r in rows] == ["INC-RESOLVED"]

    @pytest.mark.asyncio
    async def test_date_range_filter_limits_rows(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EXPFILT2")
        await _grant_owner(db, admin_user, carrier)
        await _incident(
            db,
            carrier,
            number="INC-JAN",
            when=datetime(2026, 1, 10, tzinfo=UTC),
        )
        await _incident(
            db,
            carrier,
            number="INC-MAR",
            when=datetime(2026, 3, 10, tzinfo=UTC),
        )

        resp = await client.get(
            _url(carrier.id),
            params={"date_from": "2026-02-01", "date_to": "2026-02-28"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        _, rows = _parse_csv(resp.text)
        assert rows == []

        resp2 = await client.get(
            _url(carrier.id),
            params={"date_from": "2026-03-01"},
            headers=_auth(admin_token),
        )
        _, rows2 = _parse_csv(resp2.text)
        assert [r["Incident Number"] for r in rows2] == ["INC-MAR"]
