"""Unit tests for ``permit_hut_service`` — NY OSCAR HUT vehicle-list support.

Covers the per-carrier tagged reply-address round-trip + signature verification,
the ``HUTVehicleList.CSV`` parser (field mapping + retained extras), attachment
sniffing, and the inbound-email router's dispatch decision.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.services.permit_hut_service import (
    _is_hut_csv_attachment,
    hut_reply_address,
    maybe_route_hut_email,
    parse_hut_carrier_id,
    parse_hut_vehicle_list_csv,
)

_SAMPLE_CSV = (
    "Series,Permit Number,VIN,Vehicle Make,Vehicle Year,Unloaded Weight,"
    "Gross Weight,Owner Equip Number,License Plate Jur,License Plate Number,"
    "Permit Issue Date\n"
    "25,#G24282,3AKJJHDR1VSXC4755,FRTLIN,2027,18000,80000,,OH,PXF9375,07/15/2026\n"
    "25,#F98508,3AKJHHDR4RSLK4596,FRTLIN,2024,19000,80000,4596,OH,PXF9195,06/22/2026\n"
)


class TestReplyAddressRoundTrip:
    def test_round_trip(self):
        addr = hut_reply_address(4821)
        assert "+hut-4821-" in addr
        assert addr.endswith("@fleetmule.com")
        assert parse_hut_carrier_id(addr) == 4821

    def test_upper_cased_reply_address_still_parses(self):
        # OSCAR echoes the reply address back upper-cased; the tag must still
        # verify case-insensitively so the CSV routes instead of being ignored.
        addr = hut_reply_address(4821)
        assert parse_hut_carrier_id(addr.upper()) == 4821

    def test_distinct_fetches_get_distinct_signatures(self):
        a1 = hut_reply_address(1)
        a2 = hut_reply_address(2)
        assert a1 != a2
        assert parse_hut_carrier_id(a1) == 1
        assert parse_hut_carrier_id(a2) == 2

    def test_tampered_signature_rejected(self):
        addr = hut_reply_address(4821)
        local, domain = addr.split("@")
        flip = "0" if local[-1] != "0" else "1"
        tampered = f"{local[:-1]}{flip}@{domain}"
        assert parse_hut_carrier_id(tampered) is None

    def test_a_new_address_carries_a_64_bit_signature(self):
        local = hut_reply_address(4821).partition("@")[0]
        sig = local.rsplit("-", 1)[1]
        assert len(sig) == 16
        int(sig, 16)

    def test_an_address_requested_with_an_8_character_tag_still_routes(
        self, monkeypatch
    ):
        """A CSV requested before the tag grew still arrives for days after."""
        # Inside the window whatever today's date is.
        monkeypatch.setattr(
            "fleetmule_core.utils.reply_tag.LEGACY_TAGS_ACCEPTED_UNTIL",
            datetime.now(UTC) + timedelta(days=1),
        )
        local, _, domain = hut_reply_address(4821).partition("@")
        assert parse_hut_carrier_id(f"{local[:-8]}@{domain}") == 4821

    def test_tampered_id_rejected(self):
        # Same signature, different carrier id → signature no longer matches.
        addr = hut_reply_address(4821)
        forged = addr.replace("hut-4821-", "hut-9999-")
        assert parse_hut_carrier_id(forged) is None

    @pytest.mark.parametrize(
        "addr",
        [
            "molly@fleetmule.com",
            "molly+other@fleetmule.com",
            "molly+hut-@fleetmule.com",
            "molly+hut-abc-def@fleetmule.com",
            "not-an-email",
            "",
        ],
    )
    def test_non_hut_addresses_return_none(self, addr):
        assert parse_hut_carrier_id(addr) is None


class TestCsvParse:
    def test_maps_fields_and_retains_extras(self):
        rows = parse_hut_vehicle_list_csv(_SAMPLE_CSV.encode("utf-8"))
        assert len(rows) == 2

        r0 = rows[0]
        # Normalized keys the snapshot normalizer reads.
        assert r0["VIN"] == "3AKJJHDR1VSXC4755"
        assert r0["Make"] == "FRTLIN"
        assert r0["ModelYear"] == "2027"
        assert r0["RegisteredState"] == "OH"
        assert r0["PlateNumber"] == "PXF9375"
        # Blank Owner Equip Number → no UnitNumber key (stays unmatched-safe).
        assert "UnitNumber" not in r0
        # Extras retained verbatim for portal_data.
        assert r0["Series"] == "25"
        assert r0["Permit Number"] == "#G24282"
        assert r0["Gross Weight"] == "80000"
        assert r0["Permit Issue Date"] == "07/15/2026"

        # Second row has an Owner Equip Number → UnitNumber populated.
        assert rows[1]["UnitNumber"] == "4596"

    def test_handles_bom_and_blank_trailing_lines(self):
        raw = ("﻿" + _SAMPLE_CSV + "\n").encode("utf-8")
        rows = parse_hut_vehicle_list_csv(raw)
        assert len(rows) == 2
        assert rows[0]["Series"] == "25"  # BOM stripped from first header

    def test_empty_csv_returns_empty_list(self):
        header = _SAMPLE_CSV.splitlines()[0]
        assert parse_hut_vehicle_list_csv(header.encode("utf-8")) == []


class TestAttachmentSniffing:
    @pytest.mark.parametrize(
        "att",
        [
            {"filename": "HUTVehicleList.CSV"},
            {"filename": "hutvehiclelist.csv"},
            {"filename": "report.csv"},
            {"filename": "data", "content_type": "text/csv"},
        ],
    )
    def test_recognizes_csv(self, att):
        assert _is_hut_csv_attachment(att) is True

    @pytest.mark.parametrize(
        "att",
        [
            {"filename": "photo.png", "content_type": "image/png"},
            {"filename": "doc.pdf", "content_type": "application/pdf"},
            {},
        ],
    )
    def test_rejects_non_csv(self, att):
        assert _is_hut_csv_attachment(att) is False


class TestMaybeRouteHutEmail:
    def test_dispatches_when_tag_and_csv_present(self, monkeypatch):
        addr = hut_reply_address(77)
        dispatched: list = []

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app,
            "send_task",
            lambda name, args=None, **kw: dispatched.append(
                {"name": name, "args": args}
            ),
        )

        payload = {
            "provider": "resend",
            "to_addresses": [addr],
            "cc_addresses": [],
            "resend_email_id": "re_abc123",
            "attachments": [
                {"attachment_id": "att_1", "filename": "HUTVehicleList.CSV"}
            ],
        }
        assert maybe_route_hut_email(payload) is True
        assert len(dispatched) == 1
        assert dispatched[0]["name"].endswith("permit_sync.ingest_hut_vehicle_list")
        assert dispatched[0]["args"] == [77, "re_abc123", "att_1"]

    def test_consumes_but_does_not_dispatch_without_attachment(self, monkeypatch):
        addr = hut_reply_address(88)
        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app,
            "send_task",
            lambda *a, **k: dispatched.append(a),
        )
        # Valid signed tag but no CSV / no resend id → consumed (True), no dispatch.
        payload = {
            "provider": "resend",
            "to_addresses": [addr],
            "attachments": [],
            "resend_email_id": "",
        }
        assert maybe_route_hut_email(payload) is True
        assert dispatched == []

    def test_ignores_non_hut_email(self, monkeypatch):
        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **k: dispatched.append(a)
        )
        payload = {
            "to_addresses": ["driver@example.com"],
            "attachments": [{"filename": "x.csv"}],
            "resend_email_id": "re_x",
        }
        assert maybe_route_hut_email(payload) is False
        assert dispatched == []
