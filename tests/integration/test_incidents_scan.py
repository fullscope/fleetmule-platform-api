"""Integration tests for ``POST /incidents/scan``.

The endpoint extracts incident fields from an uploaded document for the drawer
to auto-fill. Extraction and document-type detection are patched so no real LLM
or network calls happen. Covers the happy path, the empty-file guard, and the
carrier-permission gate (``incidents.manage``).
"""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.docs.documents import DocumentValidation
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.incident_scan import ExtractedIncidentData

DOCS = "fleetmule_core.services.docs.documents"
SCAN = "src.services.incident_scan"


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    c = Client(name="Incident Scan Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _url(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/incidents/scan"


def _files() -> dict:
    return {"file": ("report.jpg", b"\xff\xd8fakejpeg", "image/jpeg")}


def _validation() -> DocumentValidation:
    return DocumentValidation(
        document_type="Police Report",
        confidence_score=0.9,
        issuing_authority="TX",
        quality_issues=[],
    )


class TestIncidentScan:
    @pytest.mark.asyncio
    async def test_scan_returns_mapped_fields(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "INCSCAN1")
        await _grant_owner(db, admin_user, carrier)

        extracted = ExtractedIncidentData(
            incident_date=date(2025, 3, 4),
            incident_time="14:05",
            timezone="CST",
            location="I-35 mile marker 200",
            city="Austin",
            state="Texas",
            zipcode="78701",
            description="Rear-ended at a stoplight.",
            cargo_type="Refrigerated produce",
            cargo_condition="repairable",
            tractor_condition="repairable",
            trailer_condition="no_damage",
            driver_condition="minor_injuries",
            confidence_score=0.92,
        )
        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(return_value=_validation()),
            ),
            patch(
                f"{SCAN}.extract_incident_data",
                new=AsyncMock(return_value=extracted),
            ),
        ):
            resp = await client.post(
                _url(carrier.id), files=_files(), headers=_auth(admin_token)
            )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["incident_date"] == "2025-03-04"
        assert body["incident_time"] == "14:05"
        assert body["timezone"] == "CST"
        assert body["city"] == "Austin"
        assert body["state"] == "Texas"
        assert body["cargo_condition"] == "repairable"
        assert body["driver_condition"] == "minor_injuries"
        assert body["confidence_score"] == pytest.approx(0.92)

    @pytest.mark.asyncio
    async def test_scan_empty_file_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "INCSCAN2")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            files={"file": ("empty.jpg", b"", "image/jpeg")},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 400, resp.text

    @pytest.mark.asyncio
    async def test_scan_without_permission_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        carrier = await _carrier(db, "INCSCAN3")
        # Membership only — no carrier role, so no incidents.manage permission.
        m = UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        )
        await m.save(db)

        resp = await client.post(
            _url(carrier.id), files=_files(), headers=_auth(test_token)
        )
        assert resp.status_code == 403, resp.text
