"""Both CDL scan routes return the holder's address (ENG-912).

The scan result is what a candidate or driver is created from — by the web
dialog and by the assistant — and the MVR and drug-screen providers refuse an
order naming whichever part of the address is missing. The extractor read the
address and the routes dropped it, so a record created from their result had
none.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User
from fleetmule_core.services.docs.documents import (
    DocumentValidation,
    ExtractedCDLData,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import give_carrier_access, requires_eng912_core

pytestmark = requires_eng912_core

ROUTES = pytest.mark.parametrize("people", ["drivers", "candidates"])


def _scanned(**address) -> ExtractedCDLData:
    return ExtractedCDLData(
        first_name="MICHAEL",
        middle_name="DUANE",
        last_name="PERRY",
        date_of_birth=date(1966, 6, 2),
        license_number="A3552124",
        state="CA",
        expiration_date=date(2029, 6, 2),
        issue_date=date(2024, 7, 15),
        cdl_class="A",
        confidence_score=0.95,
        **address,
    )


ADDRESS = {
    "address_street": "155 SCONCE WAY",
    "address_city": "SACRAMENTO",
    # A holder living outside the issuing state, so the two cannot be confused.
    "address_state": "NV",
    "address_zip": "95838",
}


async def _scan(
    client: AsyncClient,
    db: AsyncSession,
    user: User,
    token: str,
    people: str,
    extractions: list[ExtractedCDLData],
    *,
    with_back: bool = False,
):
    carrier = Client(
        name="Scan Carrier", usdot_number="9120001", driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)

    validation = DocumentValidation(
        document_type="CDL",
        confidence_score=0.95,
        issuing_authority="CA",
        quality_issues=[],
    )
    files = {"front": ("front.jpg", b"front-bytes", "image/jpeg")}
    if with_back:
        files["back"] = ("back.jpg", b"back-bytes", "image/jpeg")

    with (
        patch(
            "fleetmule_core.services.docs.documents.preprocess_image",
            side_effect=lambda b: b,
        ),
        patch(
            "fleetmule_core.services.docs.documents.detect_document_type",
            new=AsyncMock(return_value=validation),
        ),
        patch(
            "fleetmule_core.services.docs.documents.extract_cdl_data",
            new=AsyncMock(side_effect=extractions),
        ),
    ):
        return await client.post(
            f"/api/v1/carriers/{carrier.id}/{people}/scan-cdl",
            files=files,
            headers={"Authorization": f"Bearer {token}"},
        )


class TestScanCdlReturnsTheAddress:
    """``POST …/{drivers,candidates}/scan-cdl`` — the address half of the result."""

    @ROUTES
    async def test_the_address_on_the_front_is_returned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        people: str,
    ):
        resp = await _scan(
            client, db, admin_user, admin_token, people, [_scanned(**ADDRESS)]
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["street_address"] == "155 SCONCE WAY"
        assert body["city"] == "SACRAMENTO"
        assert body["state_province"] == "NV"
        assert body["zip_postal"] == "95838"
        assert body["license_state"] == "CA", "the issuing state stays separate"

    @ROUTES
    async def test_an_address_only_the_back_carries_fills_the_gap(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        people: str,
    ):
        resp = await _scan(
            client,
            db,
            admin_user,
            admin_token,
            people,
            [_scanned(), _scanned(**ADDRESS)],
            with_back=True,
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["street_address"] == "155 SCONCE WAY"
        assert resp.json()["zip_postal"] == "95838"

    @ROUTES
    async def test_a_card_with_no_address_returns_none_of_its_parts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        people: str,
    ):
        resp = await _scan(client, db, admin_user, admin_token, people, [_scanned()])

        assert resp.status_code == 200, resp.text
        body = resp.json()
        for field in ("street_address", "city", "state_province", "zip_postal"):
            assert body[field] is None, field
