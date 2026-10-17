"""Integration tests for ``POST /compliance/inspections/scan``.

The route reads inspection reports and tickets for the manual-entry form and
saves nothing. Image preprocessing and the model call are patched; the mapping
from what was read to form values is ``tests/unit/test_inspection_scan.py``'s.
"""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from src.services.inspection_scan import (
    MAX_SCAN_FILES,
    ExtractedInspectionDocuments,
    ExtractedViolation,
)

PREPROCESS = "src.services.inspection_scan.prepare_for_reading"
EXTRACT = "src.services.inspection_scan.extract_inspection_documents"
JPEG = b"\xff\xd8\xff\xe0fakejpeg"
PDF = b"%PDF-1.3 fake"


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Inspection Scan Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _url(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/inspections/scan"


def _files(*parts: tuple[str, bytes, str]) -> list[tuple[str, tuple[str, bytes, str]]]:
    return [("files", part) for part in parts]


def _reading(usdot: str = "3452424") -> ExtractedInspectionDocuments:
    return ExtractedInspectionDocuments(
        report_number="ID3193006787",
        inspection_date=date(2026, 5, 20),
        state="Idaho",
        level="I",
        usdot_number=usdot,
        violations=[
            ExtractedViolation(
                vio_code="393.75A3-TAOL", section="393.75(a)(3)", unit="1", oos=True
            )
        ],
        confidence_score=0.88,
    )


class TestInspectionScan:
    @pytest.mark.asyncio
    async def test_pages_are_read_in_one_call_and_returned_as_form_values(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, carrier)
        extract = AsyncMock(return_value=_reading())

        with patch(PREPROCESS, side_effect=lambda b: b), patch(EXTRACT, new=extract):
            resp = await client.post(
                _url(carrier.id),
                files=_files(
                    ("page1.jpg", JPEG, "image/jpeg"),
                    ("page2.pdf", PDF, "application/pdf"),
                ),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200, resp.text
        extract.assert_awaited_once_with([JPEG, PDF])
        body = resp.json()
        assert body["report_number"] == "ID3193006787"
        assert body["inspection_date"] == "2026-05-20"
        assert body["state"] == "ID"
        assert body["level"] == 1
        assert body["oos_vehicle"] is True
        assert body["usdot_mismatch"] is False
        assert body["violations"][0]["violation_code"] == "393.75A3-TAOL"
        assert body["violations"][0]["unit_number"] == "1"

    @pytest.mark.asyncio
    async def test_saves_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, carrier)

        with (
            patch(PREPROCESS, side_effect=lambda b: b),
            patch(EXTRACT, new=AsyncMock(return_value=_reading())),
        ):
            resp = await client.post(
                _url(carrier.id),
                files=_files(("page1.jpg", JPEG, "image/jpeg")),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200, resp.text
        count = (
            await db.exec(
                select(func.count())
                .select_from(FmcsaInspection)
                .where(FmcsaInspection.client_id == carrier.id)
            )
        ).one()
        assert count == 0

    @pytest.mark.asyncio
    async def test_another_carriers_usdot_is_flagged(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3833757")
        await _grant_owner(db, admin_user, carrier)

        with (
            patch(PREPROCESS, side_effect=lambda b: b),
            patch(EXTRACT, new=AsyncMock(return_value=_reading(usdot="3452424"))),
        ):
            resp = await client.post(
                _url(carrier.id),
                files=_files(("page1.jpg", JPEG, "image/jpeg")),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200, resp.text
        assert resp.json()["usdot_number"] == "3452424"
        assert resp.json()["usdot_mismatch"] is True

    @pytest.mark.asyncio
    async def test_a_failed_reading_is_a_502_without_its_text(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, carrier)

        with (
            patch(PREPROCESS, side_effect=lambda b: b),
            patch(EXTRACT, new=AsyncMock(side_effect=RuntimeError("provider said x"))),
        ):
            resp = await client.post(
                _url(carrier.id),
                files=_files(("page1.jpg", JPEG, "image/jpeg")),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 502, resp.text
        assert "provider said" not in resp.text


class TestInspectionScanRefusals:
    @pytest.mark.asyncio
    async def test_too_many_files_is_a_400_before_any_reading(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, carrier)
        extract = AsyncMock()

        with patch(EXTRACT, new=extract):
            resp = await client.post(
                _url(carrier.id),
                files=_files(
                    *[
                        (f"p{i}.jpg", JPEG, "image/jpeg")
                        for i in range(MAX_SCAN_FILES + 1)
                    ]
                ),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 400, resp.text
        extract.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_empty_file_is_a_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            files=_files(("empty.jpg", b"", "image/jpeg")),
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text

    @pytest.mark.asyncio
    async def test_a_file_that_is_not_an_image_or_pdf_is_a_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, carrier)
        extract = AsyncMock()

        with patch(EXTRACT, new=extract):
            resp = await client.post(
                _url(carrier.id),
                files=_files(("notes.txt", b"just some text", "text/plain")),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 400, resp.text
        extract.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_without_compliance_manage_is_a_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        carrier = await _carrier(db, "3452424")
        # Membership only: no carrier role, so no compliance.manage.
        membership = UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)

        resp = await client.post(
            _url(carrier.id),
            files=_files(("page1.jpg", JPEG, "image/jpeg")),
            headers=_auth(test_token),
        )

        assert resp.status_code == 403, resp.text

    @pytest.mark.asyncio
    async def test_another_carrier_is_a_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "3452424")
        await _grant_owner(db, admin_user, mine)
        theirs = await _carrier(db, "3833757")

        resp = await client.post(
            _url(theirs.id),
            files=_files(("page1.jpg", JPEG, "image/jpeg")),
            headers=_auth(admin_token),
        )

        assert resp.status_code == 403, resp.text
