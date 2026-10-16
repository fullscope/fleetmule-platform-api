"""Unit tests — ``src/services/accusource_drug_tracking.py``'s pure parts.

What AccuSource sends was confirmed with their team (2026-10-15): numeric
``status_id`` in webhooks, text ``statusId`` on a profile read (other states as
the id in string form), drug orders marked ``serviceTypeAlias == "drug"``, and a
``drug_order_updates`` delivery with no ``type`` that names ``profileID``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.driver import Driver

from src.services import accusource_drug_tracking as t

_T0 = datetime(2026, 10, 14, 14, 34, 28, tzinfo=UTC)


def _notes(**extra) -> dict:
    return {
        "provider": "accusource",
        "profile_id": "2127264",
        "ordered_at": (_T0 - timedelta(seconds=5)).isoformat(),
        **extra,
    }


def _driver(notes: dict, status: str = "scheduled") -> Driver:
    return Driver(
        client_id=71,
        first_name="Pat",
        last_name="Tester",
        drug_test_status=status,
        drug_test_notes=notes,
    )


class TestNormalizeOrderState:
    @pytest.mark.parametrize(
        ("status_id", "text", "expected"),
        [
            (32, "Pending Submission", "pending_submission"),
            (39, "In Progress", "in_progress"),
            (66, None, "on_hold"),
            (40, None, "review"),
            (5, None, "completed"),
            (33, None, "cancelled"),
            # Profile read: text, or the id as a string.
            ("completed", None, "completed"),
            ("cancelled", None, "cancelled"),
            ("canceled", None, "cancelled"),
            ("39", None, "in_progress"),
            ("review", None, "review"),
            ("new", None, "ordered"),
        ],
    )
    def test_known_values(self, status_id, text, expected):
        assert t.normalize_order_state(status_id, text) == expected

    def test_falls_back_to_text_when_the_id_is_unknown(self):
        assert t.normalize_order_state(12, "Completed") == "completed"

    @pytest.mark.parametrize(
        "value", [None, "", "12", True, "ok", "Collection Scheduled"]
    )
    def test_unknown_is_unknown(self, value):
        assert t.normalize_order_state(value) == "unknown"


class TestVendorMilestone:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Donor registered", "registered"),
            ("Collection site assigned", "registered"),
            ("Collection Scheduled", "registered"),
            ("Specimen collected", "collected"),
            ("Specimen received at lab", "at_lab"),
            ("Laboratory result pending", "at_lab"),
            ("Sent to MRO", "mro_review"),
            ("MRO verified", "mro_review"),
        ],
    )
    def test_reads_the_milestone(self, text, expected):
        assert t.vendor_milestone(text) == expected

    @pytest.mark.parametrize("text", ["", "Report available", "Status update"])
    def test_names_nothing_it_cannot_read(self, text):
        # "available" contains "lab"; it must not read as the lab.
        assert t.vendor_milestone(text) is None


class TestPayloadShape:
    def test_drug_order_update_is_recognised_by_reg_id(self):
        assert t.is_drug_order_update({"reg_id": "R1", "profileID": 1})

    def test_drug_order_update_is_recognised_by_profile_id_spelling(self):
        assert t.is_drug_order_update({"profileID": 1, "orderId": 2})

    def test_a_typed_payload_is_not_one(self):
        assert not t.is_drug_order_update({"profile_id": 1, "status": "In Progress"})

    def test_ids_are_read_under_either_spelling(self):
        assert t.webhook_profile_id({"profileID": 2127264}) == 2127264
        assert t.webhook_profile_id({"profile_id": 7}) == 7
        assert t.webhook_client_id({"clientId": "10629"}) == "10629"
        assert t.webhook_client_id({"client_id": "5"}) == "5"


class TestDrugOrdersFromProfile:
    def test_picks_the_drug_orders(self):
        data = {
            "payload": {
                "id": 2127264,
                "orders": [
                    {"id": 1, "statusId": "39", "serviceTypeAlias": "drug"},
                    {"id": 2, "statusId": "completed", "serviceTypeAlias": "clin"},
                ],
            },
            "status": "ok",
        }
        assert [o["id"] for o in t.drug_orders_from_profile(data)] == [1]

    def test_every_order_counts_when_none_carries_an_alias(self):
        data = {"payload": {"orders": [{"id": 1, "statusId": "completed"}]}}
        assert [o["id"] for o in t.drug_orders_from_profile(data)] == [1]

    def test_no_orders_listed_is_none(self):
        assert t.drug_orders_from_profile({"payload": {"id": 1}}) is None


class TestTrackingBlock:
    def test_a_new_profile_starts_clean(self):
        notes = _notes()
        notes, _ = t.record_order_status(
            notes, order_id=10, state="in_progress", at=_T0, source="webhook"
        )
        reordered = {**notes, "profile_id": "2200000"}
        assert t.tracking_block(reordered)["orders"] == {}

    def test_a_repeated_status_is_recorded_once(self):
        notes, changed = t.record_order_status(
            _notes(), order_id=10, state="in_progress", at=_T0, source="webhook"
        )
        notes, changed_again = t.record_order_status(
            notes, order_id=10, state="in_progress", at=_T0, source="webhook"
        )
        assert changed and not changed_again
        assert len(t.tracking_block(notes)["events"]) == 1

    def test_events_are_capped(self):
        notes = _notes()
        for i in range(t.MAX_EVENTS + 5):
            notes = t.record_event(notes, "vendor", f"update {i}", at=_T0)
        events = t.tracking_block(notes)["events"]
        assert len(events) == t.MAX_EVENTS
        assert events[-1]["title"] == f"update {t.MAX_EVENTS + 4}"

    def test_live_orders_replace_what_webhooks_added(self):
        notes, _ = t.record_order_status(
            _notes(), order_id=99, state="in_progress", at=_T0, source="webhook"
        )
        notes = t.record_live_orders(
            notes, [{"id": 10, "statusId": "cancelled"}], at=_T0
        )
        block = t.tracking_block(notes)
        assert set(block["orders"]) == {"10"}
        assert block["checked_at"] == _T0.isoformat()

    def test_a_numeric_status_id_is_not_kept_as_its_label(self):
        notes = t.record_live_orders(_notes(), [{"id": 10, "statusId": "66"}], at=_T0)
        assert t.tracking_block(notes)["orders"]["10"]["status"] == "On hold"


class TestVerdict:
    def _with(self, *states) -> dict:
        notes = _notes()
        for i, state in enumerate(states):
            notes, _ = t.record_order_status(
                notes, order_id=i, state=state, at=_T0, source="webhook"
            )
        return notes

    def test_nothing_known_is_no_verdict(self):
        assert t.drug_verdict(_notes()) is None

    def test_an_open_order_is_no_verdict(self):
        assert t.drug_verdict(self._with("completed", "in_progress")) is None

    def test_all_cancelled_is_cancelled(self):
        assert t.drug_verdict(self._with("cancelled", "cancelled")) == "cancelled"

    def test_any_completed_is_completed(self):
        assert t.drug_verdict(self._with("cancelled", "completed")) == "completed"


class TestSnapshot:
    def test_a_fresh_order_is_ordered(self):
        snap = t.build_snapshot(_driver(_notes()))
        assert snap["stage"] == "ordered"
        assert [s["state"] for s in snap["steps"]] == [
            "current",
            "upcoming",
            "upcoming",
            "upcoming",
            "upcoming",
            "upcoming",
        ]
        assert snap["timeline"][-1]["title"] == "Drug test ordered"

    def test_vendor_events_move_the_stage(self):
        notes, _ = t.record_vendor_update(
            _notes(),
            {
                "short": "Specimen collected",
                "date": "2026-10-15T09:10:00Z",
                "lab": "Quest",
            },
            received_at=_T0 + timedelta(days=1),
        )
        notes, _ = t.record_vendor_update(
            notes, {"short": "Received at lab"}, received_at=_T0 + timedelta(days=2)
        )
        snap = t.build_snapshot(_driver(notes))
        assert snap["stage"] == "at_lab"
        assert snap["lab"] == "Quest"
        states = {s["key"]: s["state"] for s in snap["steps"]}
        assert states["collected"] == "done"
        # Not reported, but passed on the way to the lab.
        assert states["registered"] == "done"
        assert states["at_lab"] == "current"
        collected = next(s for s in snap["steps"] if s["key"] == "collected")
        assert collected["at"] == datetime(2026, 10, 15, 9, 10, tzinfo=UTC)
        # Newest first.
        assert snap["timeline"][0]["title"] == "Received at lab"

    def test_a_vendor_time_in_the_future_is_not_believed(self):
        """A zone-less local time read as UTC can land hours ahead."""
        notes, _ = t.record_vendor_update(
            _notes(),
            {
                "short": "Specimen collected",
                "date": (_T0 + timedelta(hours=5)).isoformat(),
            },
            received_at=_T0,
        )
        assert t.tracking_block(notes)["events"][-1]["at"] == _T0.isoformat()

    def test_on_hold_is_said(self):
        notes, _ = t.record_order_status(
            _notes(), order_id=1, state="on_hold", at=_T0, source="webhook"
        )
        snap = t.build_snapshot(_driver(notes))
        assert snap["order_state"] == "on_hold"
        assert "on hold" in snap["stage_detail"]

    def test_results_ready_is_report_ready(self):
        snap = t.build_snapshot(
            _driver(_notes(completed_at=_T0.isoformat()), status="results_ready")
        )
        assert snap["stage"] == "report_ready"
        assert all(s["state"] == "done" for s in snap["steps"])

    def test_a_cancelled_outcome_has_no_steps(self):
        notes = t._set_outcome(_notes(), "cancelled", at=_T0)
        snap = t.build_snapshot(_driver(notes))
        assert snap["stage"] == "cancelled"
        assert snap["outcome"] == "cancelled"
        assert snap["steps"] == []
        assert "nothing was tested" in snap["stage_detail"]

    def test_manual_scheduling_says_so(self):
        snap = t.build_snapshot(
            _driver(_notes(drug_screen_automatic_scheduling=False), status="pending")
        )
        assert "collection site to be chosen" in snap["stage_detail"]
