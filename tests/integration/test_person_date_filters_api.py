"""Date ranges and date sorts on the driver and candidate lists (ENG-677).

"Who was hired after October 24, 2025?", "whose CDL was issued in the last two
years?" — questions a carrier asked the assistant, which had no filter to put
them to. These drive the two list routes, the licence issue date through
create/read and the CDL scan, and the descriptions a caller reads for them.
"""

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import User
from fleetmule_core.services.docs.documents import (
    DocumentValidation,
    ExtractedCDLData,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.candidates import _CANDIDATE_SORT_COLUMNS
from src.api.v1.endpoints.drivers import _DRIVER_SORT_COLUMNS
from tests.conftest import give_carrier_access, requires_eng677_core

# Every test here needs the filters and the column; at an older core the lists
# take no date parameters at all (``PERSON_DATE_FILTERS_IN_CORE``).
pytestmark = requires_eng677_core


async def _carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Date Filters Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


async def _person(
    db: AsyncSession,
    carrier: Client,
    name: str,
    stage: LifecycleStage = LifecycleStage.active,
    **dates,
) -> Driver:
    person = Driver(
        client_id=carrier.id,
        first_name=name,
        last_name="Test",
        status="active",
        driver_type="company",
        lifecycle_stage=stage,
        **dates,
    )
    await person.save(db)
    return person


def _utc(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


async def _names(client: AsyncClient, token: str, path: str, **params) -> list[str]:
    resp = await client.get(
        path, params=params, headers={"Authorization": f"Bearer {token}"}
    )
    assert resp.status_code == 200, resp.text
    return [item["first_name"] for item in resp.json()["items"]]


class TestDriverListDateRanges:
    @pytest.mark.asyncio
    async def test_hired_after_a_date(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "6770001")
        await _person(db, carrier, "Before", date_of_hire=_utc(date(2025, 10, 24)))
        await _person(db, carrier, "After", date_of_hire=_utc(date(2025, 11, 3)))
        await _person(db, carrier, "Unknown")

        names = await _names(
            client,
            admin_token,
            f"/api/v1/carriers/{carrier.id}/drivers/",
            date_of_hire_from="2025-10-25",
        )

        assert names == ["After"]

    @pytest.mark.asyncio
    async def test_licence_issued_in_the_last_two_years_sorted_newest_first(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "6770002")
        await _person(db, carrier, "Old", license_issue_date=date(2019, 3, 1))
        await _person(db, carrier, "Newer", license_issue_date=date(2025, 2, 13))
        await _person(db, carrier, "Newest", license_issue_date=date(2026, 3, 30))
        await _person(db, carrier, "Unknown")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            params={
                "license_issue_date_from": "2024-09-18",
                "sort_by": "license_issue_date",
                "sort_order": "desc",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert [(i["first_name"], i["license_issue_date"]) for i in items] == [
            ("Newest", "2026-03-30"),
            ("Newer", "2025-02-13"),
        ]

    @pytest.mark.asyncio
    async def test_the_list_carries_the_licence_dates_but_no_date_of_birth(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Filtered and sorted by a date of birth, a list never returns one: it
        is a bulk read, and a DOB is served one record at a time."""
        carrier = await _carrier(db, admin_user, "6770003")
        await _person(
            db,
            carrier,
            "Dated",
            date_of_birth=date(1994, 2, 1),
            license_issue_date=date(2025, 2, 13),
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        item = resp.json()["items"][0]
        assert "date_of_birth" not in item
        assert item["license_issue_date"] == "2025-02-13"

    @pytest.mark.asyncio
    async def test_an_inverted_range_is_refused_rather_than_answered_empty(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "6770004")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            params={"date_of_hire_from": "2026-01-01", "date_of_hire_to": "2025-01-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422
        assert "date_of_hire_from" in resp.json()["detail"]


class TestCandidateListDateRanges:
    @pytest.mark.asyncio
    async def test_born_in_a_range(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "6770005")
        for name, born in [
            ("Eighties", date(1988, 1, 22)),
            ("Nineties", date(1994, 2, 1)),
            ("Noughties", date(2000, 4, 8)),
        ]:
            await _person(
                db, carrier, name, stage=LifecycleStage.screening, date_of_birth=born
            )

        names = await _names(
            client,
            admin_token,
            f"/api/v1/carriers/{carrier.id}/candidates/",
            date_of_birth_from="1990-01-01",
            date_of_birth_to="1999-12-31",
        )

        assert names == ["Nineties"]

    @pytest.mark.asyncio
    async def test_candidates_sort_by_licence_expiry_with_unknown_last(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "6770006")
        await _person(
            db,
            carrier,
            "Later",
            stage=LifecycleStage.lead,
            license_expiry=_utc(date(2029, 1, 23)),
        )
        await _person(db, carrier, "Unknown", stage=LifecycleStage.lead)
        await _person(
            db,
            carrier,
            "Sooner",
            stage=LifecycleStage.lead,
            license_expiry=_utc(date(2026, 10, 1)),
        )

        names = await _names(
            client,
            admin_token,
            f"/api/v1/carriers/{carrier.id}/candidates/",
            sort_by="license_expiry",
            sort_order="asc",
        )

        assert names == ["Sooner", "Later", "Unknown"]


class TestLicenceIssueDateRoundTrip:
    @pytest.mark.asyncio
    async def test_create_candidate_keeps_the_issue_date(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "6770007")
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            json={
                "first_name": "Murod",
                "last_name": "Arslanov",
                "email": "murod.arslanov@example.com",
                "license_expiry": "2029-01-23T00:00:00Z",
                "license_issue_date": "2025-02-13",
            },
            headers=headers,
        )
        assert created.status_code == 201, created.text
        assert created.json()["license_issue_date"] == "2025-02-13"

        fetched = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{created.json()['id']}",
            headers=headers,
        )
        assert fetched.json()["license_issue_date"] == "2025-02-13"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("people", ["drivers", "candidates"])
    async def test_both_cdl_scans_return_the_issue_date(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        people: str,
    ):
        """The add-person dialog calls one or the other by mode, and prefills
        the issue date from whichever answered."""
        carrier = await _carrier(db, admin_user, "6770008")
        scanned = ExtractedCDLData(
            first_name="Murod",
            middle_name=None,
            last_name="Arslanov",
            date_of_birth=date(1988, 1, 22),
            license_number="35345124",
            state="PA",
            expiration_date=date(2029, 1, 23),
            issue_date=date(2025, 2, 13),
            cdl_class="A",
            confidence_score=0.95,
        )
        validation = DocumentValidation(
            document_type="CDL",
            confidence_score=0.95,
            issuing_authority=None,
            quality_issues=[],
        )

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
                new=AsyncMock(return_value=scanned),
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/{people}/scan-cdl",
                files={"front": ("cdl.jpg", b"not-really-a-jpeg", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200, resp.text
        assert resp.json()["license_issue_date"] == "2025-02-13"
        assert resp.json()["license_expiry"] == "2029-01-23"


class TestWhatACallerIsTold:
    """The descriptions are the tool schema a model reads before calling."""

    def test_sort_by_names_every_column_each_list_accepts(self):
        from src.main import app

        schema = app.openapi()
        for path, columns in (
            ("/api/v1/carriers/{client_id}/drivers/", _DRIVER_SORT_COLUMNS),
            ("/api/v1/carriers/{client_id}/candidates/", _CANDIDATE_SORT_COLUMNS),
        ):
            params = {p["name"]: p for p in schema["paths"][path]["get"]["parameters"]}
            description = params["sort_by"]["description"]
            assert all(column in description for column in columns), path

    def test_every_date_bound_says_who_it_leaves_out(self):
        from src.main import app

        schema = app.openapi()
        params = {
            p["name"]: p
            for p in schema["paths"]["/api/v1/carriers/{client_id}/drivers/"]["get"][
                "parameters"
            ]
        }
        bounds = [name for name in params if name.endswith(("_from", "_to"))]
        assert len(bounds) == 8
        for name in bounds:
            assert "left out" in params[name]["description"], name
