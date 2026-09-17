"""Integration tests — ``default_providers.{mvr,drug_test} = "disabled"``.

A carrier can turn a screening service off entirely. When it is off, every
endpoint that would order, schedule, or record that screening must return an
error, regardless of which vendor the endpoint implements. Read-only status
endpoints and manual step completion stay available so historical results
remain visible and recruiters can still close a step they ran off-platform.

No vendor is mocked here on purpose: the gate must reject the request *before*
any outbound call or prepaid debit, so a real network call would surface as a
test failure rather than a pass.
"""

from __future__ import annotations

from datetime import date

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    Driver,
    LifecycleStage,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.billing import balance_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import SCREENING_ACCOUNTS_IN_CORE

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# A schema-valid MedStop order body. Values are never used — the provider gate
# is the first statement in the handler — but the body must validate to get past
# FastAPI's 422 and actually reach that gate.
_MEDSTOP_ORDER_BODY = {
    "applicant_id": "12345",
    "location_id": "678",
    "request_date": "2030-01-15",
    "request_time": "09:00",
    "search_zip": "75001",
}


async def _make_carrier(
    db: AsyncSession,
    owner: User,
    *,
    usdot: str,
    mvr: str | None = None,
    drug_test: str | None = None,
) -> Client:
    """Create a carrier whose default_providers are set as given."""
    default_providers: dict[str, str] = {}
    if mvr is not None:
        default_providers["mvr"] = mvr
    if drug_test is not None:
        default_providers["drug_test"] = drug_test

    carrier = Client(
        name="Disabled Providers Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings={"default_providers": default_providers}
        if default_providers
        else None,
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    carrier.owner_id = owner.id
    await carrier.save(db)
    return carrier


async def _make_candidate(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Disabled",
        last_name="Provider",
        license_number="DL111222",
        license_state="TX",
        date_of_birth=date(1988, 6, 15),
        lifecycle_stage=LifecycleStage.screening,
    )
    await driver.save(db)
    return driver


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _detail(resp) -> str:
    body = resp.json()
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        return str(detail.get("error_message", detail))
    return str(detail)


# ---------------------------------------------------------------------------
# Settings round-trip
# ---------------------------------------------------------------------------


class TestDisabledProviderSettings:
    """PATCH/GET /api/v1/carriers/{carrier_id}/settings"""

    @pytest.mark.asyncio
    async def test_can_select_disabled_for_both_services(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="DISABLED01")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"default_providers": {"mvr": "disabled", "drug_test": "disabled"}},
        )

        assert resp.status_code == 200
        assert resp.json()["default_providers"] == {
            "mvr": "disabled",
            "drug_test": "disabled",
        }

    @pytest.mark.asyncio
    async def test_disabled_survives_a_settings_read(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The regression that matters: never silently coerced to a live vendor."""
        carrier = await _make_carrier(
            db, admin_user, usdot="DISABLED02", mvr="disabled", drug_test="disabled"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        providers = resp.json()["default_providers"]
        assert providers["mvr"] == "disabled"
        assert providers["drug_test"] == "disabled"

    @pytest.mark.asyncio
    async def test_disabling_one_service_leaves_the_other_live(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="DISABLED03")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"default_providers": {"mvr": "disabled"}},
        )

        assert resp.status_code == 200
        providers = resp.json()["default_providers"]
        assert providers["mvr"] == "disabled"
        assert providers["drug_test"] == "medstop"

    @pytest.mark.asyncio
    async def test_unknown_provider_value_is_still_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="DISABLED04")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"default_providers": {"mvr": "not_a_vendor"}},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_can_re_enable_a_disabled_service(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot="DISABLED05", mvr="disabled"
        )

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"default_providers": {"mvr": "tazworks"}},
        )

        assert resp.status_code == 200
        assert resp.json()["default_providers"]["mvr"] == "tazworks"

    @pytest.mark.asyncio
    async def test_can_select_i3screen_drug_test(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCREEN01")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"default_providers": {"drug_test": "i3screen"}},
        )

        assert resp.status_code == 200
        providers = resp.json()["default_providers"]
        assert providers["drug_test"] == "i3screen"
        assert providers["mvr"] == "tazworks"

        read = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
        )
        assert read.status_code == 200
        assert read.json()["default_providers"]["drug_test"] == "i3screen"


# ---------------------------------------------------------------------------
# MVR — every ordering path is blocked
# ---------------------------------------------------------------------------


class TestDisabledMvrBlocksOrdering:
    """POST/GET /api/v1/carriers/{client_id}/candidates/{candidate_id}/mvr*"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("post", "run-mvr"),
            ("post", "mvr/tazworks/order"),
            ("post", "mvr/accusource/order"),
            pytest.param(
                "post",
                "mvr/starpoint/order",
                marks=pytest.mark.skipif(
                    not SCREENING_ACCOUNTS_IN_CORE,
                    reason="fleetmule-core pin predates the StarPoint MVR provider",
                ),
            ),
            ("get", "mvr/accusource/prefill"),
        ],
    )
    async def test_mvr_endpoints_return_400_when_disabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        method: str,
        path: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot=f"MVROFF{path[:4]}", mvr="disabled"
        )
        candidate = await _make_candidate(db, carrier.id)

        url = f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/{path}"
        resp = await getattr(client, method)(url, headers=_auth(admin_token))

        assert resp.status_code == 400, resp.text
        assert "MVR screening is turned off" in _detail(resp)

    @pytest.mark.asyncio
    async def test_blocked_run_mvr_does_not_debit_prepaid_balance(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The gate runs before the charge path — a rejected order costs nothing."""
        carrier = await _make_carrier(db, admin_user, usdot="MVROFFBAL", mvr="disabled")
        candidate = await _make_candidate(db, carrier.id)
        await balance_service.credit(
            db, admin_user.id, 5000, description="seed", created_by=admin_user.id
        )
        account = await balance_service.get_account(db, admin_user.id)
        before = account.balance_cents

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400
        account = await balance_service.get_account(db, admin_user.id)
        assert account.balance_cents == before

    @pytest.mark.asyncio
    async def test_no_mvr_order_is_recorded_on_the_candidate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="MVROFFORD", mvr="disabled")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400
        await db.refresh(candidate)
        assert candidate.mvr_order_id is None
        assert candidate.mvr_status is None
        assert candidate.mvr_ordered_at is None

    @pytest.mark.asyncio
    async def test_disabling_mvr_does_not_block_drug_test_ordering(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Services are independent — the drug-test gate must not fire."""
        carrier = await _make_carrier(
            db, admin_user, usdot="MVROFFIND", mvr="disabled", drug_test="medstop"
        )
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/drug-test/result",
            headers=_auth(admin_token),
            json={"result": "passed"},
        )

        assert resp.status_code == 200


@pytest.mark.skipif(
    not SCREENING_ACCOUNTS_IN_CORE,
    reason="fleetmule-core pin predates the StarPoint MVR provider",
)
class TestStarpointProviderMismatch:
    """A carrier not set to StarPoint cannot order through the StarPoint route."""

    @pytest.mark.asyncio
    async def test_ordering_starpoint_when_carrier_uses_another_provider_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot="SPMISMATCH", mvr="tazworks"
        )
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/mvr/starpoint/order",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text
        detail = _detail(resp)
        assert "tazworks" in detail
        assert "starpoint" in detail


# ---------------------------------------------------------------------------
# Drug test — every ordering / scheduling / recording path is blocked
# ---------------------------------------------------------------------------


class TestDisabledDrugTestBlocksOrdering:
    """POST/PUT /api/v1/carriers/{client_id}/candidates/{candidate_id}/drug-test/*"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("post", "drug-test/medstop/order", _MEDSTOP_ORDER_BODY),
            ("post", "drug-test/quest/order", {}),
            ("post", "drug-test/accusource/order", None),
            ("get", "drug-test/quest/prefill", None),
            ("get", "drug-test/accusource/prefill", None),
            (
                "post",
                "drug-test/schedule",
                {"scheduling_url": "https://example.com/book"},
            ),
            ("put", "drug-test/result", {"result": "passed"}),
        ],
    )
    async def test_drug_test_endpoints_return_400_when_disabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        method: str,
        path: str,
        body: dict | None,
    ):
        carrier = await _make_carrier(
            db,
            admin_user,
            usdot=f"DTOFF{abs(hash(path)) % 10000:04d}",
            drug_test="disabled",
        )
        candidate = await _make_candidate(db, carrier.id)
        # Consent granted so the provider gate — not a missing prerequisite —
        # is what rejects the request.
        candidate.application_consent_status = ApplicationConsentStatus.submitted
        await candidate.save(db)

        url = f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/{path}"
        kwargs = {"headers": _auth(admin_token)}
        if body is not None:
            kwargs["json"] = body
        resp = await getattr(client, method)(url, **kwargs)

        # 400 = our gate. 422 would mean the request died on body validation
        # before reaching the gate, which would leave the gate untested.
        assert resp.status_code == 400, resp.text
        assert "Drug test screening is turned off" in _detail(resp)

    @pytest.mark.asyncio
    async def test_no_drug_test_state_is_written_when_disabled(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot="DTOFFSTAT", drug_test="disabled"
        )
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/drug-test/schedule",
            headers=_auth(admin_token),
            json={"scheduling_url": "https://example.com/book"},
        )

        assert resp.status_code == 400
        await db.refresh(candidate)
        assert candidate.drug_test_status is None
        assert candidate.drug_test_notes is None


class TestEnabledProviderStillEnforcesConsent:
    """The provider gate was hoisted above the consent check in the AccuSource /
    Quest order paths so the disabled message wins. Consent must still be
    enforced for a carrier whose provider is live."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider", "path"),
        [
            ("accusource", "drug-test/accusource/order"),
            ("quest", "drug-test/quest/order"),
        ],
    )
    async def test_missing_consent_still_blocks_when_provider_is_live(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        provider: str,
        path: str,
    ):
        carrier = await _make_carrier(
            db,
            admin_user,
            usdot=f"CONSENT{provider[:3].upper()}",
            drug_test=provider,
        )
        candidate = await _make_candidate(db, carrier.id)  # no consent recorded

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/{path}",
            headers=_auth(admin_token),
            json={},
        )

        assert resp.status_code == 400, resp.text
        assert "consent is required" in _detail(resp)


# ---------------------------------------------------------------------------
# What stays available while a service is disabled
# ---------------------------------------------------------------------------


class TestDisabledProviderKeepsReadAndManualPaths:
    @pytest.mark.asyncio
    async def test_mvr_status_get_still_works(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Historical results must stay visible for DOT recordkeeping."""
        carrier = await _make_carrier(db, admin_user, usdot="MVROFFGET", mvr="disabled")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_status = "clear"
        candidate.mvr_result = "pass"
        await candidate.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/mvr",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "clear"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("step", ["mvr", "drug_test"])
    async def test_manual_step_completion_still_works(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        step: str,
    ):
        """The escape hatch: a carrier running the screening off-platform must
        still be able to close the step, or enforce_order strands candidates."""
        carrier = await _make_carrier(
            db,
            admin_user,
            usdot=f"MANUAL{step[:3].upper()}",
            mvr="disabled",
            drug_test="disabled",
        )
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/complete-step",
            headers=_auth(admin_token),
            json={"step": step, "notes": "Ran outside Fleetmule"},
        )

        assert resp.status_code == 200, resp.text
