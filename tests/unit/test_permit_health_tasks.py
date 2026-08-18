"""``permit_health`` task-module tests — orchestrator + per-portal check.

Browser automation itself stays out of CI: every test here stubs
``permit_sync._verify_credentials`` (the same coroutine the "Verify
Credentials" button uses) rather than driving a real portal client, per the
ticket's explicit browser-tests-stay-out-of-CI instruction. Reachability is
stubbed at the ``httpx.AsyncClient`` seam the same way
``test_permit_dev_alert_service.py`` stubs Slack/Telegram.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitStatus,
    VehiclePermit,
)
from fleetmule_core.models.permit_health import PermitPortalHealthCheck
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import permit_health as ph
from src.workers.tasks import permit_sync

# ── Helpers ──────────────────────────────────────────────────────────────────


@asynccontextmanager
async def _db_context(db):
    yield db


def _patch_db(monkeypatch, db):
    monkeypatch.setattr(ph, "get_async_db", lambda: _db_context(db))


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Health Check Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _verified_config(
    db: AsyncSession,
    carrier: Client,
    portal: str,
    *,
    last_sync_status: str | None = "success",
) -> CarrierPermitConfig:
    credential = ClientCredential(
        client_id=carrier.id,
        portal_name=f"{portal}_permit_portal",
        permit_type=portal,
        username="u",
        password="p",
        status=CredentialStatus.verified,
    )
    await credential.save(db)
    config = CarrierPermitConfig(
        client_id=carrier.id,
        permit_type=portal,
        credential_id=credential.id,
        is_active=True,
        credential_verified=True,
        last_sync_status=last_sync_status,
    )
    await config.save(db)
    return config


def _mock_reachability_ok(monkeypatch):
    resp = MagicMock()
    resp.status_code = 200

    class FakeAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kw):
            return resp

    monkeypatch.setattr(ph.httpx, "AsyncClient", FakeAsyncClient)


def _mock_verify_credentials(monkeypatch, result=None, *, side_effect=None):
    mock = AsyncMock()
    if side_effect is not None:
        mock.side_effect = side_effect
    else:
        mock.return_value = result
    monkeypatch.setattr(permit_sync, "_verify_credentials", mock)
    return mock


def _mock_alerts(monkeypatch):
    """Stub the two dev-alert entry points this module calls."""
    from src.services import permit_dev_alert_service as svc

    fail_mock = AsyncMock()
    recovery_mock = AsyncMock()
    monkeypatch.setattr(svc, "report_permit_failure", fail_mock)
    monkeypatch.setattr(svc, "report_permit_recovery", recovery_mock)
    return fail_mock, recovery_mock


# ── Portal derivation ────────────────────────────────────────────────────────


class TestLivePortals:
    def test_only_authenticate_capable_portals_are_included(self):
        live = ph._live_portals()
        assert set(live) == {
            "oregon",
            "kentucky",
            "new_york",
            "new_mexico",
            "california_ctc",
        }
        # Lease/IRP have no AUTHENTICATE capability — must never appear.
        assert "lease_agreement" not in live
        assert "irp" not in live


# ── Credential selection ─────────────────────────────────────────────────────


class TestSelectCredentialCarrier:
    async def test_no_candidate_returns_none(self, db):
        assert await ph._select_credential_carrier(db, "oregon") is None

    async def test_unverified_config_is_not_a_candidate(self, db):
        from sqlmodel import select

        carrier = await _carrier(db, "9990001")
        config = await _verified_config(db, carrier, "oregon")
        # Flip it back to unverified after creation.
        config.credential_verified = False
        await config.save(db)

        row = (
            (
                await db.execute(
                    select(CarrierPermitConfig).where(
                        CarrierPermitConfig.client_id == carrier.id
                    )
                )
            )
            .scalars()
            .first()
        )
        assert row.credential_verified is False
        assert await ph._select_credential_carrier(db, "oregon") is None

    async def test_prefers_successful_last_sync_status(self, db):
        loser = await _carrier(db, "9990002")
        await _verified_config(db, loser, "oregon", last_sync_status="failed")
        winner = await _carrier(db, "9990003")
        await _verified_config(db, winner, "oregon", last_sync_status="success")

        chosen = await ph._select_credential_carrier(db, "oregon")
        assert chosen == winner.id

    async def test_tiebreaks_on_lowest_id_and_is_deterministic(self, db):
        first = await _carrier(db, "9990004")
        await _verified_config(db, first, "kentucky", last_sync_status="success")
        second = await _carrier(db, "9990005")
        await _verified_config(db, second, "kentucky", last_sync_status="success")

        chosen_1 = await ph._select_credential_carrier(db, "kentucky")
        chosen_2 = await ph._select_credential_carrier(db, "kentucky")
        assert chosen_1 == chosen_2 == min(first.id, second.id)


# ── Orchestrator ─────────────────────────────────────────────────────────────


class TestRunPermitHealthChecks:
    async def test_dispatches_staggered_and_persists_skip_row_without_credential(
        self, db, monkeypatch, test_settings
    ):
        _patch_db(monkeypatch, db)
        monkeypatch.setattr(
            test_settings, "PERMIT_HEALTH_CHECK_PORTALS", "oregon,kentucky"
        )

        carrier = await _carrier(db, "9991001")
        await _verified_config(db, carrier, "oregon")
        # Kentucky has no candidate credential -> skip row, no dispatch.

        apply_mock = MagicMock()
        monkeypatch.setattr(ph.check_portal_health, "apply_async", apply_mock)

        result = await ph._run_permit_health_checks()

        assert result["dispatched"] == 1
        assert result["skipped_no_credential"] == 1
        apply_mock.assert_called_once_with(args=["oregon", carrier.id], countdown=0)

        from sqlmodel import select

        rows = (
            (
                await db.execute(
                    select(PermitPortalHealthCheck).where(
                        PermitPortalHealthCheck.portal == "kentucky"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1
        assert rows[0].status == "skipped"
        assert rows[0].checks["skip_reason"] == "no_candidate_credential"
        assert rows[0].carrier_id is None

    async def test_stagger_is_180_seconds_times_dispatch_index(
        self, db, monkeypatch, test_settings
    ):
        _patch_db(monkeypatch, db)
        monkeypatch.setattr(
            test_settings, "PERMIT_HEALTH_CHECK_PORTALS", "oregon,kentucky"
        )
        oregon_carrier = await _carrier(db, "9991002")
        await _verified_config(db, oregon_carrier, "oregon")
        ky_carrier = await _carrier(db, "9991003")
        await _verified_config(db, ky_carrier, "kentucky")

        apply_mock = MagicMock()
        monkeypatch.setattr(ph.check_portal_health, "apply_async", apply_mock)

        await ph._run_permit_health_checks()

        assert apply_mock.call_count == 2
        countdowns = sorted(
            call.kwargs["countdown"] for call in apply_mock.call_args_list
        )
        assert countdowns == [0, 180]

    async def test_allowlist_restricts_the_run(self, db, monkeypatch, test_settings):
        _patch_db(monkeypatch, db)
        monkeypatch.setattr(test_settings, "PERMIT_HEALTH_CHECK_PORTALS", "kentucky")
        carrier = await _carrier(db, "9991004")
        await _verified_config(db, carrier, "oregon")
        await _verified_config(db, carrier, "kentucky")

        apply_mock = MagicMock()
        monkeypatch.setattr(ph.check_portal_health, "apply_async", apply_mock)

        result = await ph._run_permit_health_checks()

        assert result["portals"] == ["kentucky"]
        apply_mock.assert_called_once()
        assert apply_mock.call_args.kwargs["args"] == ["kentucky", carrier.id]

    async def test_empty_allowlist_checks_every_live_portal(
        self, db, monkeypatch, test_settings
    ):
        _patch_db(monkeypatch, db)
        monkeypatch.setattr(test_settings, "PERMIT_HEALTH_CHECK_PORTALS", "")
        apply_mock = MagicMock()
        monkeypatch.setattr(ph.check_portal_health, "apply_async", apply_mock)

        result = await ph._run_permit_health_checks()

        assert set(result["portals"]) == set(ph._live_portals())

    async def test_prunes_rows_older_than_90_days(self, db, monkeypatch, test_settings):
        _patch_db(monkeypatch, db)
        monkeypatch.setattr(test_settings, "PERMIT_HEALTH_CHECK_PORTALS", "oregon")
        old_row = PermitPortalHealthCheck(
            portal="oregon",
            status="ok",
            checks={},
            carrier_id=None,
            checked_at=datetime.now(UTC) - timedelta(days=91),
        )
        await old_row.save(db)
        recent_row = PermitPortalHealthCheck(
            portal="oregon",
            status="ok",
            checks={},
            carrier_id=None,
            checked_at=datetime.now(UTC) - timedelta(days=1),
        )
        await recent_row.save(db)

        apply_mock = MagicMock()
        monkeypatch.setattr(ph.check_portal_health, "apply_async", apply_mock)

        result = await ph._run_permit_health_checks()

        assert result["pruned"] == 1

        from sqlmodel import select

        remaining = (
            (await db.execute(select(PermitPortalHealthCheck.id))).scalars().all()
        )
        assert recent_row.id in remaining
        assert old_row.id not in remaining


# ── check_portal_health ──────────────────────────────────────────────────────


class TestCheckPortalHealthOk:
    async def test_ok_login_persists_ok_row_no_alert(self, db, monkeypatch):
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)
        _mock_verify_credentials(
            monkeypatch, result={"success": True, "message": "Credentials verified"}
        )
        fail_mock, recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("oregon", 42)

        assert result["status"] == "ok"
        fail_mock.assert_not_called()
        recovery_mock.assert_not_called()

        from sqlmodel import select

        row = (
            (
                await db.execute(
                    select(PermitPortalHealthCheck).where(
                        PermitPortalHealthCheck.portal == "oregon"
                    )
                )
            )
            .scalars()
            .first()
        )
        assert row is not None
        assert row.status == "ok"
        assert row.checks["login"]["ok"] is True
        assert row.checks["reachability"]["ok"] is True
        assert row.carrier_id == 42
        # SQLite hands DateTime(timezone=True) values back tz-naive on
        # read-back (unlike Postgres) — assert presence, not tz-awareness.
        assert row.checked_at is not None


class TestCheckPortalHealthStructuralFailure:
    async def test_structural_failure_alerts_once_with_is_health_check_true(
        self, db, monkeypatch
    ):
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)
        _mock_verify_credentials(
            monkeypatch,
            result={
                "success": False,
                "error": "portal_layout_changed",
                "message": "Selector not found",
                "failure": {
                    "category": "portal_layout_changed",
                    "detail": "Selector not found",
                    "portal_issue": None,
                    "evidence": {},
                },
            },
        )
        fail_mock, recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("new_york", 7)

        assert result["status"] == "failed"
        assert result["alerted"] is True
        fail_mock.assert_called_once()
        recovery_mock.assert_not_called()
        kwargs = fail_mock.call_args.kwargs
        assert kwargs["is_health_check"] is True
        assert kwargs["portal"] == "new_york"
        assert kwargs["carrier_id"] == 7
        assert kwargs["operation"] == "health_check"
        assert kwargs["error_code"] == "portal_layout_changed"

    async def test_credential_class_failure_still_alerts_bypassing_operator_gate(
        self, db, monkeypatch
    ):
        """Ticket-critical: the ordinary operator-error gate never fires for
        health checks — a credential/lockout-class login failure IS the
        signal this feature exists to catch."""
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)
        _mock_verify_credentials(
            monkeypatch,
            result={
                "success": False,
                "error": "invalid_credentials",
                "message": "Invalid username or password",
                "failure": {
                    "category": "invalid_credentials",
                    "detail": "Invalid username or password",
                    "portal_issue": None,
                    "evidence": {},
                },
            },
        )
        fail_mock, _recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("oregon", 8)

        assert result["status"] == "failed"
        assert result["alerted"] is True
        fail_mock.assert_called_once()


class TestCheckPortalHealthTransientFailure:
    async def test_first_transient_failure_is_degraded_and_silent(
        self, db, monkeypatch
    ):
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)
        _mock_verify_credentials(
            monkeypatch,
            result={
                "success": False,
                "error": "portal_unavailable",
                "message": "Timed out",
                "failure": {
                    "category": "portal_unavailable",
                    "detail": "Timed out",
                    "portal_issue": "The portal is not responding",
                    "evidence": {},
                },
            },
        )
        fail_mock, recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("kentucky", 11)

        assert result["status"] == "degraded"
        assert result["alerted"] is False
        fail_mock.assert_not_called()
        recovery_mock.assert_not_called()

    async def test_second_consecutive_transient_failure_alerts(self, db, monkeypatch):
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)

        prior = PermitPortalHealthCheck(
            portal="kentucky",
            status="degraded",
            checks={"login": {"category": "portal_unavailable"}},
            carrier_id=11,
            checked_at=datetime.now(UTC) - timedelta(hours=6),
        )
        await prior.save(db)

        _mock_verify_credentials(
            monkeypatch,
            result={
                "success": False,
                "error": "portal_unavailable",
                "message": "Timed out",
                "failure": {
                    "category": "portal_unavailable",
                    "detail": "Timed out",
                    "portal_issue": "The portal is not responding",
                    "evidence": {},
                },
            },
        )
        fail_mock, recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("kentucky", 11)

        assert result["status"] == "failed"
        assert result["alerted"] is True
        fail_mock.assert_called_once()
        recovery_mock.assert_not_called()


class TestCheckPortalHealthRecovery:
    async def test_ok_after_a_failed_previous_sends_recovery_ping_no_linear(
        self, db, monkeypatch
    ):
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)

        prior = PermitPortalHealthCheck(
            portal="oregon",
            status="failed",
            checks={"login": {"category": "portal_layout_changed"}},
            carrier_id=5,
            checked_at=datetime.now(UTC) - timedelta(hours=6),
        )
        await prior.save(db)

        _mock_verify_credentials(
            monkeypatch, result={"success": True, "message": "Credentials verified"}
        )
        fail_mock, recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("oregon", 5)

        assert result["status"] == "ok"
        fail_mock.assert_not_called()
        recovery_mock.assert_called_once_with(portal="oregon", carrier_id=5)


class TestCheckPortalHealthSkipGuards:
    async def test_skips_when_an_inventory_fetch_is_active(self, db, monkeypatch):
        _patch_db(monkeypatch, db)
        fetch = PermitInventoryFetch(
            client_id=9, permit_type="oregon", status=PermitFetchStatus.in_progress
        )
        await fetch.save(db)

        verify_mock = _mock_verify_credentials(monkeypatch, result={"success": True})
        result = await ph._check_portal_health("oregon", 9)

        assert result == {"status": "skipped", "reason": "active_inventory_fetch"}
        verify_mock.assert_not_called()

    async def test_skips_when_a_permit_run_is_in_progress(self, db, monkeypatch):
        _patch_db(monkeypatch, db)
        carrier = await _carrier(db, "9992001")
        from fleetmule_core.models.driver import Vehicle

        vehicle = Vehicle(client_id=carrier.id, unit_number="H-01")
        await vehicle.save(db)
        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type="kentucky",
            status=PermitStatus.triggered,
        )
        await permit.save(db)

        verify_mock = _mock_verify_credentials(monkeypatch, result={"success": True})
        result = await ph._check_portal_health("kentucky", carrier.id)

        assert result == {"status": "skipped", "reason": "active_permit_run"}
        verify_mock.assert_not_called()

    async def test_skips_when_last_ok_check_is_recent(self, db, monkeypatch):
        _patch_db(monkeypatch, db)
        recent_ok = PermitPortalHealthCheck(
            portal="new_mexico",
            status="ok",
            checks={},
            carrier_id=3,
            checked_at=datetime.now(UTC) - timedelta(minutes=10),
        )
        await recent_ok.save(db)

        verify_mock = _mock_verify_credentials(monkeypatch, result={"success": True})
        result = await ph._check_portal_health("new_mexico", 3)

        assert result == {"status": "skipped", "reason": "recent_ok"}
        verify_mock.assert_not_called()

    async def test_skips_when_quarantined_after_a_lockout_failure(
        self, db, monkeypatch
    ):
        _patch_db(monkeypatch, db)
        lockout = PermitPortalHealthCheck(
            portal="california_ctc",
            status="failed",
            checks={"login": {"category": "account_locked"}},
            failure_summary={"category": "account_locked"},
            carrier_id=4,
            checked_at=datetime.now(UTC) - timedelta(hours=1),
        )
        await lockout.save(db)

        verify_mock = _mock_verify_credentials(monkeypatch, result={"success": True})
        result = await ph._check_portal_health("california_ctc", 4)

        assert result == {"status": "skipped", "reason": "quarantined"}
        verify_mock.assert_not_called()


class TestCheckPortalHealthNeverMutates:
    async def test_login_failure_never_touches_credential_verified(
        self, db, monkeypatch
    ):
        """Reused verbatim from permit_sync — this task must never flip
        credential_verified/last_sync_status itself, and _verify_credentials
        already promises not to on failure. Pin that nothing in this module
        writes to CarrierPermitConfig at all."""
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)
        carrier = await _carrier(db, "9993001")
        config = await _verified_config(db, carrier, "oregon")

        _mock_verify_credentials(
            monkeypatch,
            result={
                "success": False,
                "error": "invalid_credentials",
                "failure": {
                    "category": "invalid_credentials",
                    "detail": "bad password",
                    "portal_issue": None,
                    "evidence": {},
                },
            },
        )
        _mock_alerts(monkeypatch)

        await ph._check_portal_health("oregon", carrier.id)

        await db.refresh(config)
        assert config.credential_verified is True


class TestVerifyCredentialsSuppressDevAlert:
    async def test_inner_alert_is_suppressed_while_health_checks_own_policy_still_applies(
        self, db, monkeypatch
    ):
        """Regression pin for the review fix: ``_run_login_check`` must pass
        ``suppress_dev_alert=True`` through to ``permit_sync._verify_credentials``,
        which must thread it to every ``_alert_credential_verify_failure`` call
        site as ``suppress=True``. Without this, a health-check login failure
        would *also* fire the ordinary, non-health-check alert — on a
        byte-identical fingerprint to a real operator's failed "Verify
        Credentials" click — which could dedupe onto (and bump) a real
        customer's open Linear issue, and would bypass this task's own
        2-consecutive-transient-failures policy (paging on every blip).

        Deliberately patches ``_alert_credential_verify_failure`` rather than
        ``_verify_credentials`` itself, so the *real* verify-credentials login
        flow runs end to end (via a fake portal client forced to fail) —
        proving the suppression is actually threaded through the real call
        chain, not just asserted against a full-function stub.
        """
        _patch_db(monkeypatch, db)
        _mock_reachability_ok(monkeypatch)
        # `_verify_credentials` isn't mocked in this test (see docstring) —
        # it opens its own `get_async_db()` (imported at module level in
        # permit_sync.py), which by default would point at a brand-new,
        # table-less in-memory SQLite engine distinct from the shared `db`
        # fixture. Patch that seam too so it sees the config/credential rows
        # just created below.
        monkeypatch.setattr(permit_sync, "get_async_db", lambda: _db_context(db))

        carrier = await _carrier(db, "9994001")
        await _verified_config(db, carrier, "oregon")

        class _FailingOregonClient:
            async def login_via_browser(self):
                from fleetmule_core.integrations.permits.http_base import (
                    PermitFailureSummary,
                    PermitLoginError,
                )

                raise PermitLoginError(
                    PermitFailureSummary(
                        title="Oregon login failed",
                        detail="Timed out waiting for the portal",
                        category="portal_unavailable",
                        portal_issue="Oregon Trucking Online is not responding",
                    )
                )

        monkeypatch.setattr(
            permit_sync,
            "_get_portal_client",
            lambda *a, **kw: _FailingOregonClient(),
        )

        inner_alert_mock = AsyncMock()
        monkeypatch.setattr(
            permit_sync, "_alert_credential_verify_failure", inner_alert_mock
        )
        fail_mock, recovery_mock = _mock_alerts(monkeypatch)

        result = await ph._check_portal_health("oregon", carrier.id)

        # The real login flow ran and reached its own alert call site...
        inner_alert_mock.assert_called_once()
        # ...but with suppress=True, so that call is a guaranteed no-op —
        # the ordinary, non-health-check alert never fires.
        assert inner_alert_mock.call_args.kwargs["suppress"] is True

        # This task's own alert policy still applies on top: a first
        # transient failure is silently degraded, not alerted.
        assert result["status"] == "degraded"
        fail_mock.assert_not_called()
        recovery_mock.assert_not_called()
