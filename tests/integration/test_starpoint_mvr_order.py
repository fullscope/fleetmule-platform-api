"""Integration tests for the StarPoint MVR order route and its refresh/backfill
branches.

Route: ``POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/mvr/starpoint/order``

Ticket 5 (starpoint-mvr-5-api-order-and-polling.md). Skipped whole-module via
``requires_screening_accounts_core`` while the pinned ``fleetmule-core`` predates
``screening_account_service`` / the StarPoint MVR provider (tickets 1-4's core
release) — see that marker in ``tests/conftest.py``.

No real network call is ever made: every test that reaches
``StarpointClient`` monkeypatches its wizard/search methods directly, the
same pattern ``test_starpoint_account_endpoints.py`` uses for ``.login``.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock

import pytest
from fleetmule_core.integrations.starpoint.client import StarpointClient
from fleetmule_core.integrations.starpoint.failures import (
    StarpointOperationError,
    invalid_credentials_failure,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_screening_account import ScreeningAccountProvider
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from fleetmule_core.services.screening_account_service import upsert_screening_account
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import give_carrier_access, requires_screening_accounts_core

pytestmark = requires_screening_accounts_core


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, owner: User, *, usdot: str, mvr: str = "starpoint"
) -> Client:
    carrier = Client(
        name="StarPoint Order Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings={"default_providers": {"mvr": mvr}},
    )
    await carrier.save(db)
    await give_carrier_access(db, owner, carrier)
    return carrier


async def _make_candidate(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Grace",
        last_name="Hopper",
        email="grace@starpoint-order.test",
        license_number="DL777888",
        license_state="TX",
        date_of_birth=date(1985, 3, 12),
        phone="2145550199",
        status=DriverStatus.background_check,
    )
    await driver.save(db)
    await DriverApplication(
        driver_id=driver.id,
        first_name="Grace",
        last_name="Hopper",
        fcra_consent=True,
        psp_consent=True,
        drug_alcohol_consent=True,
        street_address="1 Compiler Way",
        city="Austin",
        state_province="TX",
        zip_postal="78701",
    ).save(db)
    return driver


async def _make_screening_account(db: AsyncSession, client_id: int, actor_id: int):
    return await upsert_screening_account(
        db,
        client_id=client_id,
        provider=ScreeningAccountProvider.starpoint,
        account_number="CUST123",
        username="portaluser",
        password="hunter2",
        actor_id=actor_id,
    )


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _detail(resp) -> str:
    """The human-readable text of an error response, whatever its shape:
    a portal failure answers ``{"code", "message"}``, the 429 from
    ``_raise_domain_error`` ``{"error_message"}``, everything else a string."""
    body = resp.json()
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("error_message") or detail)
    return str(detail)


def _patch_order_wizard(monkeypatch, *, existing_reference_id: str | None = None):
    """Stand in for the four-postback order wizard with no network call.

    ``existing_reference_id`` set makes ``find_order_by_reference`` behave as
    if StarPoint already has an order under our ``Reference`` (the
    idempotency probe reusing an existing order rather than placing a new
    one).
    """
    from fleetmule_core.integrations.starpoint.client import OrderPlaced
    from fleetmule_core.integrations.starpoint.parse import SearchRow

    async def _fake_find_order_by_reference(self, reference: str, **_kwargs):
        # ``expected_last_name`` / ``expected_first_name`` are accepted and
        # ignored here — the name cross-check is covered by core's client tests.
        if existing_reference_id is None:
            return None
        return SearchRow(
            applicant_name="Grace Hopper",
            report_type="MVR (TX)",
            state="TX",
            status="pending",
            ordered_at=None,
            report_handle="MVRDR1",
            reference_id=existing_reference_id,
        )

    async def _fake_order_mvr(self, applicant, *, reference, confirm=False):
        return OrderPlaced(
            reference=reference, reference_id="998877", confirmed=confirm
        )

    monkeypatch.setattr(
        StarpointClient, "find_order_by_reference", _fake_find_order_by_reference
    )
    monkeypatch.setattr(StarpointClient, "order_mvr", _fake_order_mvr)


@pytest.fixture(autouse=True)
def _no_redis_no_capsolver(test_settings, monkeypatch):
    """No live Redis / CapSolver needed — every login is monkeypatched away."""
    monkeypatch.setattr(test_settings, "CAPSOLVER_API_KEY", SecretStr(""))
    monkeypatch.setattr(test_settings, "REDIS_URL", None)


# ---------------------------------------------------------------------------
# Happy path — order placed, vendor-billed
# ---------------------------------------------------------------------------


class TestOrderStarpointMvr:
    @pytest.mark.asyncio
    async def test_order_places_and_returns_pending_candidate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPORDER01")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)
        _patch_order_wizard(monkeypatch)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["mvr_provider"] == "starpoint"
        assert body["mvr_order_id"] == "998877"
        assert body["mvr_status"] == "pending"
        assert body["balance_alert"] is None

    @pytest.mark.asyncio
    async def test_order_never_charges_or_debits_prepaid_balance(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Vendor-billed: no Fleetmule prepaid debit, no delinquency gate."""
        import src.api.v1.endpoints.candidates as candidates_module

        async def _must_not_be_called(*args, **kwargs):
            raise AssertionError("StarPoint orders must never reach this")

        monkeypatch.setattr(candidates_module, "ensure_can_charge", _must_not_be_called)
        monkeypatch.setattr(candidates_module, "_debit_screening", _must_not_be_called)

        carrier = await _make_carrier(db, admin_user, usdot="SPORDER02")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)
        _patch_order_wizard(monkeypatch)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["balance_alert"] is None

    @pytest.mark.asyncio
    async def test_run_mvr_routes_to_starpoint_and_stays_uncharged(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """``run-mvr`` (the provider-agnostic dispatcher) with a carrier whose
        default is StarPoint routes there and is likewise never charged —
        pins that ``charge=(mvr_provider == "tazworks")`` still yields False."""
        import src.api.v1.endpoints.candidates as candidates_module

        async def _must_not_be_called(*args, **kwargs):
            raise AssertionError("StarPoint orders must never reach this")

        monkeypatch.setattr(candidates_module, "ensure_can_charge", _must_not_be_called)
        monkeypatch.setattr(candidates_module, "_debit_screening", _must_not_be_called)

        carrier = await _make_carrier(db, admin_user, usdot="SPORDER03")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)
        _patch_order_wizard(monkeypatch)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["mvr_provider"] == "starpoint"
        assert body["balance_alert"] is None

    @pytest.mark.asyncio
    async def test_order_adopts_existing_starpoint_order_by_reference(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """An order for ``FM-<driver_id>`` already on the portal (name
        cross-checked by the client) is adopted, never re-ordered: the
        existing Referenceid is stamped so the report is fetched for free."""
        carrier = await _make_carrier(db, admin_user, usdot="SPORDER04")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)
        _patch_order_wizard(monkeypatch, existing_reference_id="555444")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["mvr_order_id"] == "555444"


# ---------------------------------------------------------------------------
# Failure modes — never a 500
# ---------------------------------------------------------------------------


class TestOrderStarpointMvrFailureModes:
    @pytest.mark.asyncio
    async def test_no_account_configured_returns_4xx_not_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPORDER05")
        candidate = await _make_candidate(db, carrier.id)
        # No screening account row created.

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code < 500, resp.text
        assert resp.status_code >= 400
        assert "starpoint" in _detail(resp).lower()

    @pytest.mark.asyncio
    async def test_held_redis_claim_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A held claim (double-tap / retry) renders as 409, not 400 — the
        web client shows 409/429 as a warning, never a red "failed" toast.
        Rendered from the ``already_in_flight`` category, not a substring
        match on a ``DomainValidationError`` message."""
        from fleetmule_core.integrations.starpoint.failures import (
            StarpointOperationError,
            already_in_flight_failure,
        )

        import src.api.v1.endpoints.candidates as candidates_module

        async def _fake_order_starpoint_mvr(
            db,
            *,
            actor,
            client_id,
            candidate,
            redis=None,
            capsolver_api_key="",
            license_confirmed=False,
        ):
            raise StarpointOperationError(
                already_in_flight_failure(
                    reason=(
                        "Another MVR order request for this driver "
                        "is already in progress."
                    )
                )
            )

        monkeypatch.setattr(
            candidates_module.hiring_service,
            "order_starpoint_mvr",
            _fake_order_starpoint_mvr,
        )

        carrier = await _make_carrier(db, admin_user, usdot="SPORDER06")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 409, resp.text
        # ``code`` is what tells this harmless double tap apart from the
        # other two 409s (``already_ordered``, ``order_outcome_unknown``).
        detail = resp.json()["detail"]
        assert detail["code"] == "already_in_flight"
        assert detail["message"].startswith(
            "Another MVR order request for this driver is already in progress."
        )

    @pytest.mark.asyncio
    async def test_portal_login_failure_returns_4xx_not_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        async def _fake_login(self):
            raise StarpointOperationError(invalid_credentials_failure())

        monkeypatch.setattr(StarpointClient, "login", _fake_login)

        async def _fake_find_order_by_reference(self, reference: str, **_kwargs):
            # find_order_by_reference is what triggers the first login.
            raise StarpointOperationError(invalid_credentials_failure())

        monkeypatch.setattr(
            StarpointClient, "find_order_by_reference", _fake_find_order_by_reference
        )

        carrier = await _make_carrier(db, admin_user, usdot="SPORDER07")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code < 500, resp.text
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert detail["code"] == "invalid_credentials"
        # The suggested action is folded in for a 400 too — it is the half
        # that tells the carrier what to fix.
        assert "update them, then retry" in detail["message"]

    @pytest.mark.asyncio
    async def test_run_mvr_outcome_unknown_is_a_409_the_client_can_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """``run-mvr``'s StarPoint branch answers through the same mapper as
        the order route. ``order_outcome_unknown`` is the 409 that must never
        read as "already in flight": the order may have been placed and
        charged, and the message says to check the portal first."""
        from fleetmule_core.integrations.starpoint.failures import (
            order_outcome_unknown_failure,
        )

        async def _fake_order_mvr(self, applicant, *, reference, confirm=False):
            raise StarpointOperationError(
                order_outcome_unknown_failure(reference), confirm_sent=True
            )

        carrier = await _make_carrier(db, admin_user, usdot="SPORDER10")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)
        _patch_order_wizard(monkeypatch)
        monkeypatch.setattr(StarpointClient, "order_mvr", _fake_order_mvr)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert detail["code"] == "order_outcome_unknown"
        assert "verify in the Starpoint portal before re-ordering" in detail["message"]


# ---------------------------------------------------------------------------
# Permission and tenant-isolation gates
# ---------------------------------------------------------------------------


class TestOrderStarpointMvrPermissions:
    @pytest.mark.asyncio
    async def test_order_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """``test_token`` authenticates as ``test_user``, who is given carrier
        membership here with ``viewer`` (read-only — lacks ``hiring.manage``)
        so the 403 below proves the permission gate, not a bare lack of
        carrier access."""
        carrier = await _make_carrier(db, admin_user, usdot="SPORDER08")
        candidate = await _make_candidate(db, carrier.id)
        await _make_screening_account(db, carrier.id, admin_user.id)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(test_token),
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_cross_tenant_order_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``admin_user`` has ``hiring.manage`` on carrier A but the candidate
        belongs to carrier B — ``DriverDep`` must refuse the mismatch rather
        than ``ClientDep``'s carrier-membership check, which passes here."""
        carrier_a = await _make_carrier(db, admin_user, usdot="SPORDER09A")
        carrier_b = Client(
            name="StarPoint Order Test Carrier B",
            usdot_number="SPORDER09B",
            driver_count=0,
            vehicle_count=0,
            settings={"default_providers": {"mvr": "starpoint"}},
        )
        await carrier_b.save(db)
        candidate_b = await _make_candidate(db, carrier_b.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier_a.id}/candidates/{candidate_b.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code in (403, 404)


# ---------------------------------------------------------------------------
# refresh-mvr / backfill-mvr-pdf — StarPoint branches
# ---------------------------------------------------------------------------


def _patch_build_starpoint_mvr_service(monkeypatch, mock_service):
    """Stand in for ``build_starpoint_mvr_service`` with a fake service that
    never touches the network — ``refresh_mvr_status`` and
    ``backfill_mvr_pdf`` both do a bare ``from ... import
    build_starpoint_mvr_service`` inside the route function body, so patching
    the name on the source module (rather than on ``candidates`` module) is
    what a request-time import actually picks up."""

    async def _fake_build(db, client_id, *, redis=None, capsolver_api_key=""):
        return mock_service

    monkeypatch.setattr(
        "fleetmule_core.services.mvr_service.starpoint_provider"
        ".build_starpoint_mvr_service",
        _fake_build,
    )


class TestRefreshStaleTazworksOrder:
    """A pending MVRCheck.com order from before that service became
    unavailable cannot be looked up any more. Seen live: the status call
    answered 403 and this route answered 502 — a red failure with no way
    out. A carrier that has moved on gets told what to do instead."""

    @pytest.mark.asyncio
    async def test_refresh_on_a_starpoint_carrier_is_a_409_with_guidance(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPSTALE01")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "tazworks"
        candidate.mvr_order_id = "dbeed56c-0000-0000-0000-000000000000"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert "MVRCheck.com" in detail
        assert "re-run" in detail.lower()
        # Nothing was touched — the stale order is still there to cancel.
        await db.refresh(candidate)
        assert candidate.mvr_status == "pending"
        assert candidate.mvr_provider == "tazworks"

    @pytest.mark.asyncio
    async def test_refresh_on_a_disabled_carrier_is_a_409_too(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPSTALE02", mvr="disabled")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "tazworks"
        candidate.mvr_order_id = "dbeed56c-0000-0000-0000-000000000001"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 409, resp.text


class TestRefreshMvrStatusStarpoint:
    @pytest.mark.asyncio
    async def test_refresh_pending_status_leaves_candidate_untouched(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPREFRESH01")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_status = AsyncMock(return_value={"status": "pending"})
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        mock_service.get_order_status.assert_awaited_once_with("998877")
        body = resp.json()
        assert body["mvr_status"] == "pending"
        assert body["mvr_completed_at"] is None

    @pytest.mark.asyncio
    async def test_refresh_complete_status_without_pdf_stays_pending(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Complete per the portal but the PDF could not be fetched this pass:
        the candidate is left ``pending`` for the poller / next refresh to
        retry rather than completed with nothing on file (the attach + verdict
        path is covered by the real-savepoint test below)."""
        carrier = await _make_carrier(db, admin_user, usdot="SPREFRESH02")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_status = AsyncMock(return_value={"status": "complete"})
        mock_service.get_order_report_pdf = AsyncMock(return_value=None)
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)
        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.derive_mvr_verdict",
            lambda report: ("clear", "pass"),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["mvr_status"] == "pending"
        assert body["mvr_result"] is None
        assert body["mvr_completed_at"] is None
        assert body["mvr_report_document_id"] is None
        # Never a durable report URL for StarPoint.
        assert body["mvr_report_url"] is None

    @pytest.mark.asyncio
    async def test_refresh_complete_status_attaches_pdf_via_real_savepoint(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Runs the ``complete_starpoint_mvr`` attach branch (``db.begin_nested()``)
        against the real test-suite ``AsyncSession`` rather than a mock, so a
        SAVEPOINT incompatibility with the test DB fails here rather than only
        showing up against Postgres in production."""
        carrier = await _make_carrier(db, admin_user, usdot="SPREFRESH03")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_status = AsyncMock(return_value={"status": "complete"})
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)
        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.parse_mvr_pdf",
            lambda pdf_bytes: object(),
        )
        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.derive_mvr_verdict",
            lambda report: ("clear", "pass"),
        )

        async def _fake_attach(
            db_arg, driver, pdf_bytes, *, document_type, filename, uploaded_by_id
        ):
            return ("s3://unused-key", 888)

        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.attach_screening_report",
            _fake_attach,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["mvr_report_document_id"] == 888
        assert body["mvr_status"] == "clear"

    @pytest.mark.asyncio
    async def test_refresh_complete_status_writes_verdict_when_attach_raises(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A real ``db.begin_nested()`` SAVEPOINT rollback (triggered here by
        ``attach_screening_report`` raising) expires the driver's dirty
        attributes — the except handler in ``complete_starpoint_mvr`` must
        use locals captured before the savepoint rather than reading
        ``driver.id``/``driver.mvr_order_id`` off the now-expired instance
        (``MissingGreenlet``), and the verdict write below it must still
        land."""
        carrier = await _make_carrier(db, admin_user, usdot="SPREFRESH04")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_status = AsyncMock(return_value={"status": "complete"})
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)
        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.parse_mvr_pdf",
            lambda pdf_bytes: object(),
        )
        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.derive_mvr_verdict",
            lambda report: ("clear", "pass"),
        )

        async def _raising_attach(
            db_arg, driver, pdf_bytes, *, document_type, filename, uploaded_by_id
        ):
            raise RuntimeError("S3 upload failed")

        monkeypatch.setattr(
            "src.services.starpoint_mvr_completion.attach_screening_report",
            _raising_attach,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        # No document attached — the savepoint rolled back the insert — but
        # the verdict write outside it must still have happened.
        assert body["mvr_report_document_id"] is None
        assert body["mvr_status"] == "clear"
        assert body["mvr_completed_at"] is not None


class TestBackfillMvrPdfStarpoint:
    @pytest.mark.asyncio
    async def test_backfill_attaches_pdf_and_returns_document_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPBACKFILL01")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "clear"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)
        from fleetmule_core.integrations.starpoint.parse import MvrReport

        monkeypatch.setattr(
            "fleetmule_core.integrations.starpoint.parse.parse_mvr_pdf",
            lambda pdf_bytes: MvrReport(is_pending_placeholder=False),
        )

        async def _fake_attach(
            db, driver, pdf_bytes, *, document_type, filename, uploaded_by_id
        ):
            return ("s3://unused-key", 777)

        monkeypatch.setattr(
            "fleetmule_core.services.screening_report_service.attach_screening_report",
            _fake_attach,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["mvr_report_document_id"] == 777

    @pytest.mark.asyncio
    async def test_backfill_refuses_pending_placeholder_and_attaches_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """StarPoint's Search.aspx can flip to Complete before the report
        generator has caught up, so a "Complete" order can still return the
        "STATE IS DOWN / DO NOT RE-ORDER" placeholder PDF. Backfill must
        refuse rather than file it as the driver's MVR report."""
        carrier = await _make_carrier(db, admin_user, usdot="SPBACKFILL03")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "clear"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)
        from fleetmule_core.integrations.starpoint.parse import MvrReport

        monkeypatch.setattr(
            "fleetmule_core.integrations.starpoint.parse.parse_mvr_pdf",
            lambda pdf_bytes: MvrReport(is_pending_placeholder=True),
        )

        attach_called = False

        async def _must_not_attach(*args, **kwargs):
            nonlocal attach_called
            attach_called = True
            return ("s3://unused-key", 777)

        monkeypatch.setattr(
            "fleetmule_core.services.screening_report_service.attach_screening_report",
            _must_not_attach,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 409, resp.text
        assert attach_called is False
        await db.refresh(candidate)
        assert candidate.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_backfill_refuses_when_order_not_yet_determined(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``mvr_status`` still ``pending`` (or unset) means the order hasn't
        resolved yet — never re-order, wait for the poller/refresh."""
        carrier = await _make_carrier(db, admin_user, usdot="SPBACKFILL04")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 409, resp.text

    @pytest.mark.asyncio
    async def test_backfill_unavailable_pdf_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="SPBACKFILL02")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "starpoint"
        candidate.mvr_order_id = "998877"
        candidate.mvr_status = "clear"
        await candidate.save(db)

        mock_service = AsyncMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=None)
        _patch_build_starpoint_mvr_service(monkeypatch, mock_service)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 502, resp.text
