"""The paid screening routes refuse a licence number the CDL on file contradicts.

ENG-952: a candidate was created with a CDL number typed one digit wrong while
the CDL image sat on file unread, and a PSP and an MVR were bought on the
wrong number. fleetmule-core's ``verify_license_against_cdl`` makes the
refusal; these tests pin what the routes do with it — a 409 naming both
numbers, nothing ordered, and ``confirm_license_number=true`` as the way
through.

Skipped whole-module while the pinned fleetmule-core predates the check.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("fleetmule_core.services.screening_license_check")

from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.document import EntityDocument, EntityType  # noqa: E402
from fleetmule_core.models.driver import Driver, DriverStatus  # noqa: E402
from fleetmule_core.models.driver_application import DriverApplication  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.services.psp_service.base import PspOrderResult  # noqa: E402
from httpx import AsyncClient  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from tests.conftest import give_carrier_access, requires_p4r13_core  # noqa: E402

RECORD = "C2615706"  # typed on the record
ON_CDL = "C2515706"  # read off the CDL image


async def _setup(
    db: AsyncSession, owner: User, *, usdot: str, cdl_number: str | None
) -> tuple[Client, Driver]:
    carrier = Client(
        name="Licence Check Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings={"default_providers": {"mvr": "starpoint"}},
    )
    await carrier.save(db)
    await give_carrier_access(db, owner, carrier)
    driver = Driver(
        client_id=carrier.id,
        first_name="Kevin",
        last_name="Erhart",
        license_number=RECORD,
        license_state="CA",
        date_of_birth=date(1963, 7, 7),
        status=DriverStatus.screening,
    )
    await driver.save(db)
    await DriverApplication(
        driver_id=driver.id,
        first_name="Kevin",
        last_name="Erhart",
        fcra_consent=True,
        psp_consent=True,
        street_address="1 Main St",
        city="Los Angeles",
        state_province="CA",
        zip_postal="90001",
    ).save(db)
    if cdl_number is not None:
        await EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="CDL Front",
            extracted_data={"license_number": cdl_number},
        ).save(db)
    return carrier, driver


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _assert_mismatch(resp, purpose: str) -> None:
    assert resp.status_code == 409, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "license_mismatch"
    assert detail["ordered_license_number"] == RECORD
    assert detail["from_record"] is True
    assert detail["cdl_license_number"] == ON_CDL
    assert isinstance(detail["cdl_document_id"], int)
    assert purpose in detail["message"]


# ---------------------------------------------------------------------------
# PSP — the route orders straight from the provider, so it asks for the check
# ---------------------------------------------------------------------------

_PSP_ORDER = PspOrderResult(
    order_id="T1",
    status="clear",
    report_url=None,
    auth_code=None,
    inspection_count=0,
    violation_count=0,
    crash_count=0,
    oos_rate=0.0,
    raw={},
)


def _psp_patches(mock_psp):
    return (
        patch(
            "fleetmule_core.services.psp_service.get_psp_service",
            return_value=mock_psp,
        ),
        patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=MagicMock(upload_file=MagicMock(return_value=True)),
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ),
    )


class TestRunPspLicenseCheck:
    @pytest.mark.asyncio
    async def test_mismatch_is_refused_and_orders_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot="LIC952001", cdl_number=ON_CDL
        )
        mock_psp = MagicMock(order_psp=AsyncMock(return_value=_PSP_ORDER))
        p1, p2, p3 = _psp_patches(mock_psp)
        with p1, p2, p3:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/run-psp",
                headers=_auth(admin_token),
            )

        _assert_mismatch(resp, "PSP report")
        mock_psp.order_psp.assert_not_called()
        await db.refresh(driver)
        assert driver.psp_ordered_at is None

    @pytest.mark.asyncio
    async def test_confirmed_mismatch_orders(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot="LIC952002", cdl_number=ON_CDL
        )
        mock_psp = MagicMock(order_psp=AsyncMock(return_value=_PSP_ORDER))
        mock_psp.download_report_pdf = AsyncMock(return_value=None)
        p1, p2, p3 = _psp_patches(mock_psp)
        with p1, p2, p3:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/run-psp",
                params={"confirm_license_number": "true"},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200, resp.text
        mock_psp.order_psp.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_matching_cdl_orders_without_confirmation(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot="LIC952003", cdl_number=RECORD
        )
        mock_psp = MagicMock(order_psp=AsyncMock(return_value=_PSP_ORDER))
        mock_psp.download_report_pdf = AsyncMock(return_value=None)
        p1, p2, p3 = _psp_patches(mock_psp)
        with p1, p2, p3:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/run-psp",
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200, resp.text
        mock_psp.order_psp.assert_awaited_once()


# ---------------------------------------------------------------------------
# MVR — core refuses inside the shared order path; the routes map it
# ---------------------------------------------------------------------------


class _FakeMvrService:
    def __init__(self):
        self.order_calls = 0

    def is_configured(self):
        return True

    async def order_mvr(self, driver, ssn=None, options=None):
        self.order_calls += 1
        return SimpleNamespace(applicant_id="A1", order_id="O1")


@pytest.fixture()
def fake_mvr(monkeypatch):
    service = _FakeMvrService()

    async def _build(db_arg, client_id_arg, **kwargs):
        return service

    monkeypatch.setattr(
        "fleetmule_core.services.mvr_service.starpoint_provider"
        ".build_starpoint_mvr_service",
        _build,
    )
    return service


#: Each route with a USDOT number of its own, since every test makes a carrier.
_MVR_ROUTES = {"mvr/starpoint/order": "LIC952100", "run-mvr": "LIC952200"}


@pytest.mark.parametrize("route", list(_MVR_ROUTES), ids=["starpoint", "run-mvr"])
class TestMvrLicenseCheck:
    @pytest.mark.asyncio
    async def test_mismatch_is_refused_and_orders_nothing(
        self, client, db, admin_user, admin_token, fake_mvr, route
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot=_MVR_ROUTES[route], cdl_number=ON_CDL
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/{route}",
            headers=_auth(admin_token),
        )

        _assert_mismatch(resp, "MVR")
        assert fake_mvr.order_calls == 0

    @pytest.mark.asyncio
    async def test_confirmation_reaches_the_order(
        self, client, db, admin_user, admin_token, fake_mvr, route
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot=_MVR_ROUTES[route] + "1", cdl_number=ON_CDL
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/{route}",
            params={"confirm_license_number": "true"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert fake_mvr.order_calls == 1


# ---------------------------------------------------------------------------
# H-062 — the refusal is recorded as its own event, not as an order failure
# ---------------------------------------------------------------------------


async def _refusal_events(db: AsyncSession, carrier_id: int):
    from fleetmule_core.models.domain_event import DomainEvent
    from sqlmodel import select

    rows = await db.exec(select(DomainEvent).where(DomainEvent.client_id == carrier_id))
    return list(rows.all())


class TestRefusalIsRecordedAsItsOwnEvent:
    @requires_p4r13_core
    @pytest.mark.asyncio
    async def test_psp_refusal_records_screening_order_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot="LIC952301", cdl_number=ON_CDL
        )
        mock_psp = MagicMock(order_psp=AsyncMock(return_value=_PSP_ORDER))
        p1, p2, p3 = _psp_patches(mock_psp)
        with p1, p2, p3:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/run-psp",
                headers=_auth(admin_token),
            )

        _assert_mismatch(resp, "PSP report")
        events = await _refusal_events(db, carrier.id)
        assert [e.event_type for e in events] == ["screening_order_refused"]
        event = events[0]
        assert event.entity_id == driver.id
        assert event.actor_user_id == admin_user.id
        assert event.payload["screening_type"] == "psp"
        assert event.payload["reason"] == "license_mismatch"
        # No licence digits at all, not even a masked tail.
        assert not any("last4" in key for key in event.payload)
        for number in (RECORD, ON_CDL):
            assert number not in str(event.payload)
            assert number[-4:] not in str(event.payload)

    @requires_p4r13_core
    @pytest.mark.asyncio
    async def test_mvr_refusal_names_the_provider(
        self, client, db, admin_user, admin_token, fake_mvr
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot="LIC952302", cdl_number=ON_CDL
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        _assert_mismatch(resp, "MVR")
        (event,) = await _refusal_events(db, carrier.id)
        assert event.event_type == "screening_order_refused"
        assert event.payload["screening_type"] == "mvr"
        assert event.payload["provider"] == "starpoint"

    @requires_p4r13_core
    @pytest.mark.asyncio
    async def test_a_confirmed_order_records_no_refusal(
        self, client, db, admin_user, admin_token, fake_mvr
    ):
        carrier, driver = await _setup(
            db, admin_user, usdot="LIC952303", cdl_number=ON_CDL
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/run-mvr",
            params={"confirm_license_number": "true"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert [
            e
            for e in await _refusal_events(db, carrier.id)
            if e.event_type == "screening_order_refused"
        ] == []


def _mismatch_error():
    from fleetmule_core.services.screening_license_check import LicenseMismatchError

    return LicenseMismatchError(
        ordered_license_number=RECORD,
        from_record=True,
        cdl_license_number=ON_CDL,
        cdl_document_id=1,
        purpose="MVR",
    )


class TestVendorRoutesRecordTheRefusal:
    """The tazworks and accusource routes refuse inside core's order function."""

    @requires_p4r13_core
    @pytest.mark.parametrize(
        ("route", "target", "provider", "usdot"),
        [
            (
                "mvr/tazworks/order",
                "fleetmule_core.services.hiring_service.order_tazworks_mvr",
                "tazworks",
                "LIC952410",
            ),
            (
                "mvr/accusource/order",
                "fleetmule_core.services.hiring_service.order_accusource_mvr",
                "accusource",
                "LIC952411",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_refusal_is_409_and_recorded_with_provider(
        self, client, db, admin_user, admin_token, route, target, provider, usdot
    ):
        carrier, driver = await _setup(db, admin_user, usdot=usdot, cdl_number=ON_CDL)

        with patch(target, new=AsyncMock(side_effect=_mismatch_error())):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/{route}",
                headers=_auth(admin_token),
            )

        assert resp.status_code == 409, resp.text
        assert resp.json()["detail"]["code"] == "license_mismatch"
        (event,) = await _refusal_events(db, carrier.id)
        assert event.event_type == "screening_order_refused"
        assert event.payload["provider"] == provider
        assert event.payload["screening_type"] == "mvr"
        assert not any("last4" in key for key in event.payload)


class TestRefusalEventIsIndependentOfTheRequestSession:
    @requires_p4r13_core
    @pytest.mark.asyncio
    async def test_event_survives_the_request_session_rolling_back(self, tmp_path):
        """Only the event is committed, in a session of its own: a rollback of
        the request session (as on a 409) neither removes it nor is it what
        committed it, so an earlier flushed write is still rolled back."""
        from fastapi import HTTPException
        from fleetmule_core.models.domain_event import DomainEvent
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlmodel import SQLModel, select
        from sqlmodel.ext.asyncio.session import AsyncSession as SqlModelSession

        from src.api.v1.endpoints.candidates import _raise_license_mismatch

        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'ev.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(
                    lambda c: SQLModel.metadata.create_all(
                        c, tables=[DomainEvent.__table__]
                    )
                )
            candidate = SimpleNamespace(
                id=7, client_id=3, first_name="Kevin", last_name="Erhart"
            )
            request_db = SqlModelSession(bind=engine, expire_on_commit=False)
            with pytest.raises(HTTPException) as caught:
                await _raise_license_mismatch(
                    _mismatch_error(),
                    db=request_db,
                    candidate=candidate,
                    actor=SimpleNamespace(id=None),
                    screening_type="mvr",
                    provider="tazworks",
                )
            assert caught.value.status_code == 409
            await request_db.rollback()
            await request_db.close()

            async with SqlModelSession(bind=engine) as check:
                rows = (await check.exec(select(DomainEvent))).all()
            assert [r.event_type for r in rows] == ["screening_order_refused"]
            assert rows[0].entity_id == 7
        finally:
            await engine.dispose()
