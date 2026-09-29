"""Unit tests for the pure ``fetch_full_inventory`` helpers in permit_sync.

These cover the deterministic, DB-free helpers the full-inventory fetch worker
relies on: portal-row normalisation, de-duplication, permit-PDF filename
building, the per-unit document download shim, and the portal-label lookup.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fleetmule_core.integrations.permits.http_base import (
    PermitFailureSummary,
    PermitOperationError,
)
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitType,
)

from src.services.permit_fetch_service import close_stale_fetch, stale_reason
from src.workers.tasks.permit_sync import (
    _dedupe_portal_vehicles,
    _download_permit_doc,
    _normalize_portal_vehicle,
    _permit_doc_filename,
    _portal_label,
)

# ---------------------------------------------------------------------------
# _normalize_portal_vehicle
# ---------------------------------------------------------------------------


class TestNormalizePortalVehicle:
    def test_maps_pascal_case_keys(self):
        raw = {
            "VIN": "1HGCM82633A123456",
            "UnitNumber": "T-100",
            "PlateNumber": "ABC123",
            "RegisteredState": "KY",
            "ModelYear": "2020",
            "MakeDescription": "Kenworth",
            "Guid": "guid-abc",
        }
        norm = _normalize_portal_vehicle(raw)
        assert norm == {
            "vin": "1HGCM82633A123456",
            "unit_number": "T-100",
            "plate_number": "ABC123",
            "registered_state": "KY",
            "model_year": "2020",
            "make": "Kenworth",
            "portal_guid": "guid-abc",
        }

    def test_maps_snake_case_keys(self):
        """Already-normalised snake_case rows are tolerated too."""
        raw = {
            "vin": "2FMDK3GC4BB111111",
            "unit_number": "U-9",
            "plate_number": "XYZ789",
            "registered_state": "OR",
            "model_year": "2019",
            "make": "Volvo",
            "portal_guid": "guid-2",
        }
        norm = _normalize_portal_vehicle(raw)
        assert norm["vin"] == "2FMDK3GC4BB111111"
        assert norm["unit_number"] == "U-9"
        assert norm["make"] == "Volvo"
        assert norm["portal_guid"] == "guid-2"

    def test_strips_whitespace_and_treats_blank_as_none(self):
        raw = {"VIN": "  1HGCM82633A123456  ", "UnitNumber": "   "}
        norm = _normalize_portal_vehicle(raw)
        assert norm["vin"] == "1HGCM82633A123456"
        assert norm["unit_number"] is None

    def test_missing_fields_become_none(self):
        norm = _normalize_portal_vehicle({})
        assert all(v is None for v in norm.values())

    def test_model_year_drops_thousands_separator(self):
        assert (
            _normalize_portal_vehicle({"model_year": "2,018"})["model_year"] == "2018"
        )
        assert _normalize_portal_vehicle({"ModelYear": 2018})["model_year"] == "2018"
        # Not a four-digit year once unformatted → kept exactly as the portal sent it.
        assert _normalize_portal_vehicle({"model_year": "18"})["model_year"] == "18"
        assert (
            _normalize_portal_vehicle({"model_year": "12,345"})["model_year"]
            == "12,345"
        )

    def test_make_falls_back_through_candidates(self):
        # MakeDescription missing → falls back to Make, then make.
        assert _normalize_portal_vehicle({"Make": "Peterbilt"})["make"] == "Peterbilt"
        assert _normalize_portal_vehicle({"make": "Mack"})["make"] == "Mack"

    def test_portal_guid_falls_back_through_candidates(self):
        assert _normalize_portal_vehicle({"PortalGUID": "g2"})["portal_guid"] == "g2"
        assert _normalize_portal_vehicle({"portal_guid": "g3"})["portal_guid"] == "g3"


# ---------------------------------------------------------------------------
# _dedupe_portal_vehicles
# ---------------------------------------------------------------------------


class TestDedupePortalVehicles:
    def test_dedupes_by_vin_case_insensitive_keeping_first(self):
        rows = [
            {"VIN": "1hgcm82633a123456", "UnitNumber": "first"},
            {"VIN": "1HGCM82633A123456", "UnitNumber": "second"},
        ]
        out = _dedupe_portal_vehicles(rows)
        assert len(out) == 1
        assert out[0]["UnitNumber"] == "first"

    def test_dedupes_by_portal_guid_when_no_vin(self):
        rows = [
            {"Guid": "same-guid", "UnitNumber": "a"},
            {"Guid": "same-guid", "UnitNumber": "b"},
        ]
        out = _dedupe_portal_vehicles(rows)
        assert len(out) == 1

    def test_dedupes_by_unit_number_when_no_vin_or_guid(self):
        rows = [
            {"UnitNumber": "U-1"},
            {"UnitNumber": "u-1"},
        ]
        out = _dedupe_portal_vehicles(rows)
        assert len(out) == 1

    def test_keeps_all_rows_without_identifying_keys(self):
        rows = [{"Make": "A"}, {"Make": "B"}, {}]
        out = _dedupe_portal_vehicles(rows)
        assert len(out) == 3

    def test_distinct_vehicles_are_all_kept(self):
        rows = [
            {"VIN": "AAA"},
            {"VIN": "BBB"},
            {"Guid": "g1"},
        ]
        out = _dedupe_portal_vehicles(rows)
        assert len(out) == 3


# ---------------------------------------------------------------------------
# _permit_doc_filename
# ---------------------------------------------------------------------------


class TestPermitDocFilename:
    def test_uses_unit_number_when_present(self):
        assert (
            _permit_doc_filename("kentucky", "T-100", "1HGCM", 5)
            == "kentucky_T-100.pdf"
        )

    def test_sanitizes_unsafe_characters(self):
        # Slashes / spaces become underscores.
        assert (
            _permit_doc_filename("kentucky", "UNIT 1/2", None, None)
            == "kentucky_UNIT_1_2.pdf"
        )

    def test_falls_back_to_vin_then_permit_id_then_literal(self):
        assert _permit_doc_filename("oregon", None, "VIN123", 7) == "oregon_VIN123.pdf"
        assert _permit_doc_filename("oregon", None, None, 7) == "oregon_7.pdf"
        assert _permit_doc_filename("oregon", None, None, None) == "oregon_permit.pdf"


# ---------------------------------------------------------------------------
# _portal_label
# ---------------------------------------------------------------------------


class TestPortalLabel:
    def test_known_portal_returns_registry_name(self):
        assert _portal_label("kentucky") == "Kentucky KYU"
        assert _portal_label("oregon") == "Oregon WMT"

    def test_unknown_portal_falls_back_to_titleized_type(self):
        assert _portal_label("some_new_portal") == "Some New Portal"


# ---------------------------------------------------------------------------
# _download_permit_doc
# ---------------------------------------------------------------------------


class _FakeGetterClient:
    """Portal client whose get_permit_document accepts (vin, unit_number)."""

    def __init__(self, result=b"%PDF-1.4 bytes"):
        self._result = result
        self.calls: list[tuple] = []

    async def get_permit_document(self, vin, unit_number=None):
        self.calls.append((vin, unit_number))
        return self._result


class TestDownloadPermitDoc:
    async def test_returns_none_when_no_vin(self):
        client = _FakeGetterClient()
        assert await _download_permit_doc(client, None, "U-1") is None
        assert client.calls == []

    async def test_returns_none_when_client_has_no_getter(self):
        class NoGetter:
            pass

        assert await _download_permit_doc(NoGetter(), "VIN1", "U-1") is None

    async def test_returns_bytes_from_two_arg_getter(self):
        client = _FakeGetterClient(result=b"pdf-data")
        out = await _download_permit_doc(client, "VIN1", "U-1")
        assert out == b"pdf-data"
        assert client.calls == [("VIN1", "U-1")]

    async def test_falls_back_to_vin_only_getter_on_type_error(self):
        """Kentucky-style getter takes only the VIN → 2-arg call TypeErrors."""
        calls: list[tuple] = []

        class VinOnlyClient:
            async def get_permit_document(self, vin):
                calls.append((vin,))
                return b"kentucky-pdf"

        out = await _download_permit_doc(VinOnlyClient(), "VIN9", "U-9")
        assert out == b"kentucky-pdf"
        assert calls == [("VIN9",)]

    async def test_permit_operation_error_returns_none(self):
        class FailingClient:
            async def get_permit_document(self, vin, unit_number=None):
                raise PermitOperationError(
                    PermitFailureSummary(
                        title="Download failed",
                        detail="portal said no",
                        category="portal_error",
                    )
                )

        assert await _download_permit_doc(FailingClient(), "VIN1", "U-1") is None

    async def test_generic_exception_returns_none(self):
        class BoomClient:
            async def get_permit_document(self, vin, unit_number=None):
                raise RuntimeError("network exploded")

        assert await _download_permit_doc(BoomClient(), "VIN1", "U-1") is None


# ---------------------------------------------------------------------------
# stale_reason / close_stale_fetch
# ---------------------------------------------------------------------------


def _fetch(**kwargs) -> PermitInventoryFetch:
    """An unsaved job row; ``created_at`` defaults to now unless overridden."""
    kwargs.setdefault("client_id", 1)
    kwargs.setdefault("permit_type", PermitType.kentucky)
    return PermitInventoryFetch(**kwargs)


def _ago(**kwargs) -> datetime:
    return datetime.now(UTC) - timedelta(**kwargs)


class TestStaleReason:
    def test_terminal_run_is_never_stale(self):
        assert stale_reason(_fetch(status=PermitFetchStatus.completed)) is None
        assert (
            stale_reason(
                _fetch(status=PermitFetchStatus.cancelled, cancel_requested=True)
            )
            is None
        )

    def test_freshly_queued_run_is_not_stale(self):
        assert stale_reason(_fetch(status=PermitFetchStatus.pending)) is None

    def test_queued_run_no_worker_claimed_is_stale(self):
        fetch = _fetch(status=PermitFetchStatus.pending, created_at=_ago(hours=3))
        assert stale_reason(fetch) == "never_started"

    def test_queued_run_waiting_its_turn_is_not_stale(self):
        """The browser worker is single-slot: an hour behind another portal run
        is normal, not wreckage."""
        fetch = _fetch(status=PermitFetchStatus.pending, created_at=_ago(minutes=90))
        assert stale_reason(fetch) is None

    def test_cancel_a_worker_is_still_acknowledging_is_not_stale(self):
        """A live run writes progress as it winds down, bumping updated_at."""
        fetch = _fetch(
            status=PermitFetchStatus.in_progress,
            cancel_requested=True,
            started_at=_ago(minutes=40),
            updated_at=_ago(seconds=30),
        )
        assert stale_reason(fetch) is None

    def test_cancel_nothing_acknowledged_is_stale(self):
        fetch = _fetch(
            status=PermitFetchStatus.pending,
            cancel_requested=True,
            created_at=_ago(minutes=30),
            updated_at=_ago(minutes=25),
        )
        assert stale_reason(fetch) == "cancel_unacknowledged"

    def test_run_past_the_task_time_limit_is_stale(self):
        fetch = _fetch(
            status=PermitFetchStatus.in_progress, started_at=_ago(minutes=90)
        )
        assert stale_reason(fetch) == "worker_lost"

    def test_long_but_live_run_is_not_stale(self):
        fetch = _fetch(
            status=PermitFetchStatus.in_progress, started_at=_ago(minutes=50)
        )
        assert stale_reason(fetch) is None

    def test_new_york_parked_awaiting_its_csv_email_is_not_stale(self):
        """NY holds in_progress for hours by design — sweep_stale_hut_requests
        owns its timeout."""
        fetch = _fetch(
            permit_type=PermitType.new_york,
            status=PermitFetchStatus.in_progress,
            started_at=_ago(hours=6),
        )
        assert stale_reason(fetch) is None

    def test_naive_timestamp_is_read_as_utc(self):
        """SQLite hands back naive datetimes; they must not blow up the math."""
        fetch = _fetch(
            status=PermitFetchStatus.pending,
            created_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=3),
        )
        assert stale_reason(fetch) == "never_started"


class TestCloseStaleFetch:
    def test_uncancelled_run_closes_as_failed_with_a_summary(self):
        fetch = _fetch(status=PermitFetchStatus.pending, created_at=_ago(hours=3))
        close_stale_fetch(fetch, "never_started")
        assert fetch.status == PermitFetchStatus.failed
        assert fetch.failure_summary["category"] == "worker_unavailable"
        assert "Kentucky KYU" in fetch.error_message
        assert fetch.completed_at is not None
        # A late delivery of the original task must bail on this flag.
        assert fetch.cancel_requested is True

    def test_cancelled_run_closes_as_cancelled_without_an_error(self):
        fetch = _fetch(
            status=PermitFetchStatus.pending,
            cancel_requested=True,
            error_message="stale message from an earlier run",
        )
        close_stale_fetch(fetch, "cancel_unacknowledged")
        assert fetch.status == PermitFetchStatus.cancelled
        assert fetch.error_message is None
        assert fetch.failure_summary is None
