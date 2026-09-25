"""The fleet-vs-portal audit that the daily permit sweep runs.

This is the half of the feature that decides whether a carrier's money gets
spent, so the tests are organised around exactly that: who is counted missing,
what happens with auto-enrollment off (alert only, nothing dispatched), and what
happens with it on (one enrollment per missing unit, plus a receipt).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Vehicle, VehicleStatus, VehicleType
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitPortalVehicle,
    PermitType,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.permit_inventory_audit import (
    audit_after_fetch,
    missing_tractors,
    unit_label,
)

# Patched where the audit module binds them, not where they are defined — the
# enrollment dispatch lives in fleetmule-core so the Telegram button can run the
# same code from a different service.
DISPATCH = "src.services.permit_inventory_audit.dispatch_enrollments"
NOTIFY = "fleetmule_core.services.notification_service.notify_client_users_rbac"


async def _carrier(db: AsyncSession, *, usdot: str, settings: dict | None = None):
    carrier = Client(name="Audit Co", usdot_number=usdot, settings=settings)
    await carrier.save(db)
    return carrier


async def _vehicle(
    db: AsyncSession,
    carrier: Client,
    *,
    unit: str,
    vin: str,
    vtype: VehicleType = VehicleType.tractor,
    archived_at=None,
    status: VehicleStatus = VehicleStatus.active,
):
    v = Vehicle(
        client_id=carrier.id,
        status=status,
        unit_number=unit,
        vin=vin,
        type=vtype,
        archived_at=archived_at,
    )
    await v.save(db)
    return v


async def _snapshot(
    db: AsyncSession, carrier: Client, fetch: PermitInventoryFetch, vehicle: Vehicle
):
    """Record that the portal knows about ``vehicle``."""
    row = PermitPortalVehicle(
        fetch_id=fetch.id,
        client_id=carrier.id,
        permit_type=fetch.permit_type,
        vin=vehicle.vin,
        unit_number=vehicle.unit_number,
        matched_vehicle_id=vehicle.id,
        is_matched=True,
    )
    await row.save(db)
    return row


async def _fetch(
    db: AsyncSession, carrier: Client, *, audit: bool = True, total_count: int = 1
):
    f = PermitInventoryFetch(
        client_id=carrier.id,
        permit_type=PermitType.kentucky,
        status=PermitFetchStatus.completed,
        audit_on_complete=audit,
        total_count=total_count,
    )
    await f.save(db)
    return f


# ---------------------------------------------------------------------------
# What counts as missing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unmatched_tractor_is_missing(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIA00001")
    fetch = await _fetch(db, carrier)
    enrolled = await _vehicle(db, carrier, unit="101", vin="1" * 17)
    await _vehicle(db, carrier, unit="102", vin="2" * 17)
    await _snapshot(db, carrier, fetch, enrolled)

    missing, total = await missing_tractors(db, carrier.id, PermitType.kentucky)

    assert [v.unit_number for v in missing] == ["102"]
    assert total == 2


@pytest.mark.asyncio
async def test_trailers_and_archived_units_are_not_counted(db: AsyncSession):
    """Matches what the permits screen has always counted — widening this would
    silently change the number operators already read."""
    from datetime import UTC, datetime

    carrier = await _carrier(db, usdot="PIA00002")
    await _vehicle(db, carrier, unit="T1", vin="3" * 17, vtype=VehicleType.trailer)
    await _vehicle(db, carrier, unit="OLD", vin="4" * 17, archived_at=datetime.now(UTC))

    missing, total = await missing_tractors(db, carrier.id, PermitType.kentucky)

    assert missing == []
    assert total == 0


@pytest.mark.parametrize(
    "status",
    [VehicleStatus.inactive, VehicleStatus.maintenance, VehicleStatus.out_of_service],
)
@pytest.mark.asyncio
async def test_units_that_are_not_in_service_are_not_counted(
    db: AsyncSession, status: VehicleStatus
):
    """Non-archived is not the same as running.

    A yard full of ``inactive`` tractors is what turned a 20-truck fleet into
    "426 of 446 not in portal" on the permits screen, and had the nightly sweep
    offer to buy permits for every one of them.
    """
    carrier = await _carrier(db, usdot=f"PIA0100{status.value[:2]}")
    await _vehicle(db, carrier, unit="PARKED", vin="9" * 17, status=status)
    await _vehicle(db, carrier, unit="RUNNING", vin="A" * 16 + "1")

    missing, total = await missing_tractors(db, carrier.id, PermitType.kentucky)

    assert [v.unit_number for v in missing] == ["RUNNING"]
    assert total == 1


@pytest.mark.asyncio
async def test_no_snapshot_means_every_tractor_is_missing(db: AsyncSession):
    """Nothing has established that any unit is enrolled, so all of them are."""
    carrier = await _carrier(db, usdot="PIA00003")
    await _vehicle(db, carrier, unit="201", vin="5" * 17)
    await _vehicle(db, carrier, unit="202", vin="6" * 17)

    missing, total = await missing_tractors(db, carrier.id, PermitType.kentucky)

    assert len(missing) == 2
    assert total == 2


@pytest.mark.asyncio
async def test_another_portals_snapshot_does_not_count(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIA00004")
    fetch = await _fetch(db, carrier)
    vehicle = await _vehicle(db, carrier, unit="301", vin="7" * 17)
    await _snapshot(db, carrier, fetch, vehicle)

    missing, _ = await missing_tractors(db, carrier.id, PermitType.oregon)

    assert [v.unit_number for v in missing] == ["301"]


# ---------------------------------------------------------------------------
# Auto-enrollment OFF (the default)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_off_alerts_and_dispatches_nothing(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIA00010")
    fetch = await _fetch(db, carrier)
    await _vehicle(db, carrier, unit="401", vin="8" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result == {"missing": 1, "enrolled": 0, "deferred": 0, "notified": True}
    dispatch.assert_not_called()
    assert notify.await_count == 1
    kwargs = notify.await_args.kwargs
    # A call to action, not a receipt.
    assert "not enrolled" in kwargs["message"]
    assert "Tap below to enroll" in kwargs["message"]

    # ...and the Telegram copy carries the button that does the enrolling.
    rows = kwargs["telegram_buttons"]
    enroll = rows[0][0]
    assert enroll["callback_data"].startswith("permit_enroll:")
    assert enroll["callback_data"].endswith(str(fetch.id))
    # Plus a link into the app, so the alert is still useful without the bot.
    assert "url" in rows[1][0]


@pytest.mark.asyncio
async def test_a_carrier_with_no_gap_is_left_alone(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIA00011")
    fetch = await _fetch(db, carrier)
    vehicle = await _vehicle(db, carrier, unit="501", vin="9" * 17)
    await _snapshot(db, carrier, fetch, vehicle)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result == {"missing": 0, "enrolled": 0, "notified": False}
    dispatch.assert_not_called()
    notify.assert_not_called()


@pytest.mark.asyncio
async def test_the_alert_names_the_carrier_it_is_about(db: AsyncSession):
    # The sweep runs per carrier and fans out to Telegram and email, where
    # nothing else on screen says whose 426 units these are.
    carrier = await _carrier(db, usdot="PIA00011")
    carrier.name = "Blue Ridge Freight"
    await carrier.save(db)
    fetch = await _fetch(db, carrier)
    await _vehicle(db, carrier, unit="501", vin="D" * 17)

    with patch(DISPATCH), patch(NOTIFY) as notify:
        notify.return_value = []
        await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert notify.await_args.kwargs["title"] == (
        "1 unit(s) missing from Kentucky KYU — Blue Ridge Freight"
    )


@pytest.mark.asyncio
async def test_min_missing_suppresses_the_alert(db: AsyncSession):
    carrier = await _carrier(
        db, usdot="PIA00012", settings={"permit_auto_enroll": {"min_missing": 5}}
    )
    fetch = await _fetch(db, carrier)
    await _vehicle(db, carrier, unit="601", vin="A" * 17)

    with patch(DISPATCH), patch(NOTIFY) as notify:
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result["missing"] == 1
    assert result["notified"] is False
    notify.assert_not_called()


# ---------------------------------------------------------------------------
# Auto-enrollment ON
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_on_dispatches_one_enrollment_per_missing_unit(db: AsyncSession):
    carrier = await _carrier(
        db, usdot="PIA00020", settings={"permit_auto_enroll": {"enabled": True}}
    )
    fetch = await _fetch(db, carrier)
    a = await _vehicle(db, carrier, unit="701", vin="B" * 17)
    b = await _vehicle(db, carrier, unit="702", vin="C" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        dispatch.return_value = (2, 0)
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result == {"missing": 2, "enrolled": 2, "deferred": 0, "notified": True}
    dispatch.assert_awaited_once()
    args, kwargs = dispatch.await_args
    assert {v.id for v in args[2]} == {a.id, b.id}
    # Nobody clicked this — the run is system-initiated.
    assert kwargs["requested_by"] is None

    # A receipt, not a second offer: re-offering enrollment here is offering
    # to pay twice.
    rows = notify.await_args.kwargs["telegram_buttons"]
    assert all("callback_data" not in b for row in rows for b in row)


@pytest.mark.asyncio
async def test_on_still_notifies_so_enrollments_are_never_silent(db: AsyncSession):
    carrier = await _carrier(
        db, usdot="PIA00021", settings={"permit_auto_enroll": {"enabled": True}}
    )
    fetch = await _fetch(db, carrier)
    await _vehicle(db, carrier, unit="801", vin="D" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        dispatch.return_value = (1, 0)
        await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert notify.await_count == 1
    assert "Auto-enrollment is on" in notify.await_args.kwargs["message"]


@pytest.mark.asyncio
async def test_one_undispatchable_unit_does_not_cost_the_rest(db: AsyncSession):
    carrier = await _carrier(
        db, usdot="PIA00022", settings={"permit_auto_enroll": {"enabled": True}}
    )
    fetch = await _fetch(db, carrier)
    await _vehicle(db, carrier, unit="901", vin="E" * 17)
    await _vehicle(db, carrier, unit="902", vin="F" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        # One of the two could not be queued.
        dispatch.return_value = (1, 0)
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result["missing"] == 2
    assert result["enrolled"] == 1
    assert result["notified"] is True


@pytest.mark.asyncio
async def test_a_malformed_settings_blob_never_enrols(db: AsyncSession):
    """Failing closed matters more here than anywhere else in settings: the
    other reading of a broken block is "spend the carrier's money"."""
    carrier = await _carrier(
        db, usdot="PIA00023", settings={"permit_auto_enroll": "enabled"}
    )
    fetch = await _fetch(db, carrier)
    await _vehicle(db, carrier, unit="1001", vin="0" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result["enrolled"] == 0
    dispatch.assert_not_called()


# ---------------------------------------------------------------------------
# Alert copy
# ---------------------------------------------------------------------------


def test_unit_label_prefers_the_unit_number():
    assert unit_label(Vehicle(unit_number="42", vin="1" * 17)) == "42"


def test_unit_label_falls_back_to_a_vin_tail():
    assert unit_label(Vehicle(unit_number="", vin="1HGCM82633A123456")) == "VIN …123456"


# ---------------------------------------------------------------------------
# The already-in-flight guard on the enrollment endpoint
# ---------------------------------------------------------------------------


class TestAddVehicleInFlightGuard:
    """Three surfaces enrol a vehicle — the permits screen, the Telegram button,
    and the nightly sweep — and on the portals that charge per vehicle a second
    enrollment is a second bill New Mexico will not credit back. They share one
    claim, so the endpoint has to honour it and say so legibly.
    """

    ENDPOINT = "/api/v1/carriers/{cid}/permits/portal/add-vehicle?permit_type=kentucky"
    CLAIM = "src.api.v1.endpoints.permit_portal.claim_enrollment"
    RELEASE = "src.api.v1.endpoints.permit_portal.release_enrollment_claim"

    async def _setup(self, db, admin_user):
        from fleetmule_core.models.carrier import UserClientMembership
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        carrier = await _carrier(db, usdot="PIA00030")
        await UserClientMembership(
            user_id=admin_user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        vehicle = await _vehicle(db, carrier, unit="900", vin="Z" * 17)
        return carrier, vehicle

    @pytest.mark.asyncio
    async def test_a_claimed_vehicle_gets_409_not_a_second_dispatch(
        self, client, db, admin_user, admin_token
    ):
        carrier, vehicle = await self._setup(db, admin_user)

        with (
            patch(self.CLAIM, AsyncMock(return_value=False)),
            patch("src.workers.celery_app.app.send_task") as send_task,
        ):
            response = await client.post(
                self.ENDPOINT.format(cid=carrier.id),
                json={"vehicle_id": vehicle.id},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 409
        send_task.assert_not_called()
        # The message has to say what is happening and why waiting matters —
        # a bare "conflict" invites exactly the retry this prevents.
        detail = response.json()["detail"]
        assert "already enrolling" in detail
        assert "twice" in detail

    @pytest.mark.asyncio
    async def test_an_unclaimed_vehicle_is_dispatched(
        self, client, db, admin_user, admin_token
    ):
        carrier, vehicle = await self._setup(db, admin_user)

        with (
            patch(self.CLAIM, AsyncMock(return_value=True)),
            patch("src.workers.celery_app.app.send_task") as send_task,
        ):
            send_task.return_value = MagicMock(id="t1")
            response = await client.post(
                self.ENDPOINT.format(cid=carrier.id),
                json={"vehicle_id": vehicle.id},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 202
        send_task.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_failed_dispatch_hands_the_claim_back(
        self, client, db, admin_user, admin_token
    ):
        """Nothing was queued, so locking the vehicle out for the claim's full
        hour would only block the operator's retry."""
        carrier, vehicle = await self._setup(db, admin_user)
        release = AsyncMock()

        with (
            patch(self.CLAIM, AsyncMock(return_value=True)),
            patch(self.RELEASE, release),
            patch(
                "src.workers.celery_app.app.send_task",
                side_effect=RuntimeError("broker down"),
            ),
        ):
            with pytest.raises(Exception):
                await client.post(
                    self.ENDPOINT.format(cid=carrier.id),
                    json={"vehicle_id": vehicle.id},
                    headers={"Authorization": f"Bearer {admin_token}"},
                )

        release.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_another_carriers_vehicle_404s_without_consuming_a_claim(
        self, client, db, admin_user, admin_token
    ):
        """Tenant isolation first: a claim keyed on an id this carrier does not
        own would let one carrier lock out another's enrollment."""
        carrier, _vehicle_ = await self._setup(db, admin_user)
        other = await _carrier(db, usdot="PIA00031")
        foreign = await _vehicle(db, other, unit="1", vin="Y" * 17)
        claim = AsyncMock(return_value=True)

        with patch(self.CLAIM, claim):
            response = await client.post(
                self.ENDPOINT.format(cid=carrier.id),
                json={"vehicle_id": foreign.id},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 404
        claim.assert_not_awaited()


# ---------------------------------------------------------------------------
# Refusing to spend on a reading we do not trust
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_empty_scrape_after_a_good_one_does_not_auto_enroll(db: AsyncSession):
    """The gap is the fleet *minus* the snapshot, and the snapshot is wiped
    before each rewrite — so a portal that renders an empty grid (drifted
    selector, dead session) looks exactly like "nothing is enrolled". With
    auto-enrollment on that would bill the entire fleet."""
    carrier = await _carrier(
        db, usdot="PIA00040", settings={"permit_auto_enroll": {"enabled": True}}
    )
    # Yesterday the portal listed units.
    await _fetch(db, carrier, total_count=12)
    # Tonight it listed none.
    fetch = await _fetch(db, carrier, total_count=0)
    await _vehicle(db, carrier, unit="1", vin="1" * 17)
    await _vehicle(db, carrier, unit="2", vin="2" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    dispatch.assert_not_called()
    assert result["enrolled"] == 0
    # Still told, and told actionably — the alert must be the call to action,
    # not a receipt for enrollments that did not happen.
    assert notify.await_count == 1
    assert "not enrolled" in notify.await_args.kwargs["message"]
    assert "Auto-enrollment is on" not in notify.await_args.kwargs["message"]


@pytest.mark.asyncio
async def test_a_first_ever_empty_portal_still_auto_enrolls(db: AsyncSession):
    """A carrier that has just opened a portal account legitimately has nothing
    on it — that is the case auto-enrollment exists for, so an empty result with
    no history must not be treated as a failure."""
    carrier = await _carrier(
        db, usdot="PIA00041", settings={"permit_auto_enroll": {"enabled": True}}
    )
    fetch = await _fetch(db, carrier, total_count=0)
    await _vehicle(db, carrier, unit="1", vin="3" * 17)

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        dispatch.return_value = (1, 0)
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    dispatch.assert_awaited_once()
    assert result["enrolled"] == 1


# ---------------------------------------------------------------------------
# The per-run cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_large_gap_is_capped_and_the_remainder_deferred(db: AsyncSession):
    """One carrier's backlog must not occupy the shared single-slot browser
    worker for the whole night."""
    from fleetmule_core.services.permit_enrollment_service import ENROLL_MAX_PER_RUN

    carrier = await _carrier(
        db, usdot="PIA00042", settings={"permit_auto_enroll": {"enabled": True}}
    )
    fetch = await _fetch(db, carrier, total_count=1)
    over = ENROLL_MAX_PER_RUN + 5
    for n in range(over):
        await _vehicle(db, carrier, unit=f"{n:04d}", vin=f"{n:017d}")

    with patch(DISPATCH) as dispatch, patch(NOTIFY) as notify:
        notify.return_value = []
        dispatch.return_value = (ENROLL_MAX_PER_RUN, 0)
        result = await audit_after_fetch(db, fetch=fetch, portal_label="Kentucky KYU")

    assert result["missing"] == over
    assert result["deferred"] == 5
    assert len(dispatch.await_args.args[2]) == ENROLL_MAX_PER_RUN
    # Said plainly, so a partial run does not read as a partial failure.
    assert "remaining 5" in notify.await_args.kwargs["message"]
