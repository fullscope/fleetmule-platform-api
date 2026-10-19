"""``build_scan_result``: what a scan read, turned into manual-inspection form values.

The fixtures are real documents' contents as printed: a California Highway
Patrol report with its ticket, an Idaho report, and a Georgia citation on its
own. No model call — the reading is given, the mapping is what is tested.
"""

from datetime import date

import pytest

from src.services.inspection_scan import (
    MAX_ENLARGE_FACTOR,
    MAX_READ_PIXELS,
    READ_WIDTH_PX,
    ExtractedCitation,
    ExtractedInspectionDocuments,
    ExtractedUnit,
    ExtractedViolation,
    build_scan_result,
    combine_readings,
    enlarged_size,
    prepare_for_reading,
)
from tests.conftest import requires_appendix_lookup_core

CARRIER_USDOT = "3452424"


def _california_report() -> ExtractedInspectionDocuments:
    return ExtractedInspectionDocuments(
        report_number="CANC2K010401",
        inspection_date=date(2026, 5, 14),
        state="CA",
        level="I - Full",
        usdot_number="3452424",
        hazmat=False,
        units=[
            ExtractedUnit(
                unit="1", unit_type="TT", make="FRHT", vin="3AKJHHFGXRSUW7466"
            ),
            ExtractedUnit(
                unit="2", unit_type="ST", make="HYTR", vin="3H3V532K4RS067006"
            ),
        ],
        violations=[
            ExtractedViolation(
                vio_code="391.41A-MCPVI",
                section="391.41(a)",
                unit="D",
                oos=True,
                citation_number="01Q20003K",
                description="Medical (Certificate) - Operating without a medical certificate",
            ),
            ExtractedViolation(
                vio_code="393.75A3-TAOLTIS",
                section="393.75(a)(3)",
                unit="1",
                oos=True,
                citation_number="WARNING",
                description="Tires - leaking in tread area",
            ),
            ExtractedViolation(
                vio_code="396.5B-HWSL",
                section="396.5(b)",
                unit="2",
                oos=False,
                description="Hubs - Wheel seal leaking",
            ),
            ExtractedViolation(
                vio_code="14600(a) CVC",
                section="392.2",
                unit="D",
                oos=False,
                description="Failure to notify DMV of a change of address",
            ),
        ],
        confidence_score=0.9,
    )


class TestInspectionFields:
    def test_report_fields_map_to_the_form(self):
        result = build_scan_result(_california_report(), carrier_usdot=CARRIER_USDOT)

        assert result.report_number == "CANC2K010401"
        assert result.inspection_date == date(2026, 5, 14)
        assert result.state == "CA"
        assert (result.level, result.level_description) == (1, "Full")
        assert result.hazmat is False
        assert result.usdot_mismatch is False

    def test_vin_make_and_type_come_from_the_power_unit(self):
        report = _california_report()
        report.units.reverse()  # unit 1 is found by number, not position

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        assert result.vin == "3AKJHHFGXRSUW7466"
        assert result.vehicle_make == "FRHT"  # as FMCSA sync stores it
        assert result.vehicle_type == "Truck Tractor"

    def test_oos_flags_follow_the_violations(self):
        result = build_scan_result(_california_report(), carrier_usdot=CARRIER_USDOT)

        assert result.oos_driver is True  # 391.41A, unit D, OOS Y
        assert result.oos_vehicle is True  # 393.75A3, unit 1, OOS Y

    def test_a_report_without_oos_violations_says_so(self):
        report = _california_report()
        for row in report.violations:
            row.oos = False

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        assert (result.oos_driver, result.oos_vehicle) == (False, False)

    @pytest.mark.parametrize(
        ("printed", "expected"),
        [
            ("I - Full", (1, "Full")),
            ("III", (3, None)),
            ("Level 2 - Walk-Around", (2, "Walk-Around")),
            ("5", (5, None)),
            ("unreadable", (None, None)),
            (None, (None, None)),
        ],
    )
    def test_level(self, printed, expected):
        report = ExtractedInspectionDocuments(level=printed)

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        assert (result.level, result.level_description) == expected

    @pytest.mark.parametrize(
        ("printed", "expected"),
        [
            ("Idaho", "ID"),
            ("ny", "NY"),
            ("DC", "DC"),
            ("Baja California", None),
            (None, None),
            # Two letters are not a state: normalize_permit_state hands these
            # back as they came, and its own set holds provinces too.
            ("ZZ", None),
            ("QX", None),
            ("AB", None),  # Alberta: not on the form's state picker
            ("PR", None),
        ],
    )
    def test_state_is_a_two_letter_code_or_nothing(self, printed, expected):
        result = build_scan_result(
            ExtractedInspectionDocuments(state=printed), carrier_usdot=CARRIER_USDOT
        )

        assert result.state == expected

    @pytest.mark.parametrize(
        ("printed", "expected"),
        [
            ("3akj hhdr7 msmu1081", "3AKJHHDR7MSMU1081"),
            ("3AKJHHDR7MSMU108", None),  # 16 characters: a misread, not a VIN
            ("3AKJHHDR7MSMU1O81", None),  # O is never in a VIN
        ],
    )
    def test_vin_is_dropped_unless_it_can_be_one(self, printed, expected):
        report = ExtractedInspectionDocuments(
            units=[ExtractedUnit(unit="1", vin=printed)]
        )

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        assert result.vin == expected


class TestViolations:
    def test_rows_map_to_form_violations(self):
        result = build_scan_result(_california_report(), carrier_usdot=CARRIER_USDOT)
        medical, tire, hub, address = result.violations

        assert medical.violation_code == "391.41A-MCPVI"
        assert (medical.violation_type, medical.unit_number) == ("driver", None)
        assert medical.oos_status is True
        assert medical.citation_number == "01Q20003K"

        assert (tire.violation_type, tire.unit_number) == ("vehicle", "1")
        assert tire.citation_number is None  # "WARNING" is not a citation number

        assert (hub.violation_type, hub.unit_number) == ("vehicle", "2")

    def test_a_state_statute_in_the_code_column_falls_back_to_the_section(self):
        result = build_scan_result(_california_report(), carrier_usdot=CARRIER_USDOT)

        assert result.violations[3].violation_code == "392.2"

    def test_a_row_with_no_federal_code_keeps_its_code_empty(self):
        report = ExtractedInspectionDocuments(
            violations=[ExtractedViolation(vio_code="40-6-241(c)(1)", unit="D")]
        )

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        assert result.violations[0].violation_code is None

    def test_an_unreadable_unit_leaves_the_type_to_the_person(self):
        report = ExtractedInspectionDocuments(
            violations=[ExtractedViolation(vio_code="392.2-SLLTL", unit=None)]
        )

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        assert result.violations[0].violation_type is None

    @requires_appendix_lookup_core
    def test_basic_and_severity_come_from_appendix_a(self):
        result = build_scan_result(_california_report(), carrier_usdot=CARRIER_USDOT)

        assert [(v.basic_category, v.severity) for v in result.violations] == [
            ("Driver Fitness", 1),
            ("Vehicle Maintenance", 8),
            ("Vehicle Maintenance", 2),  # 396.5B-HWSL's own row, not 396.5(b)'s 3
            (None, None),  # bare 392.2 carries no SMS weight
        ]

    @requires_appendix_lookup_core
    def test_basic_names_are_the_ones_sync_stores(self):
        report = ExtractedInspectionDocuments(
            violations=[ExtractedViolation(vio_code="395.8E-HOSPD", unit="D")]
        )

        result = build_scan_result(report, carrier_usdot=CARRIER_USDOT)

        # Appendix A says "HOS Compliance"; sync and the form's dropdown do not.
        assert result.violations[0].basic_category == "Hours-of-Service Compliance"
        assert result.violations[0].severity == 7


class TestCitations:
    def test_a_ticket_on_its_own(self):
        ticket = ExtractedInspectionDocuments(
            citations=[
                ExtractedCitation(
                    citation_number="E05978688",
                    violation_date=date(2026, 5, 5),
                    state="Georgia",
                    statute="40-6-241(c)(1)",
                    description="Holding/supporting wireless telecommunications device",
                    court_name="Pooler Municipal Court",
                    court_date=date(2026, 8, 4),
                )
            ]
        )

        result = build_scan_result(ticket, carrier_usdot=CARRIER_USDOT)

        assert result.report_number is None
        # A ticket says nothing about whether anything was put out of service.
        assert (result.oos_driver, result.oos_vehicle) == (None, None)
        (citation,) = result.citations
        assert citation.citation_number == "E05978688"
        assert citation.state == "GA"
        assert citation.court_date == date(2026, 8, 4)

    def test_a_ticket_usdot_is_checked_when_the_report_has_none(self):
        ticket = ExtractedInspectionDocuments(
            citations=[
                ExtractedCitation(
                    citation_number="01Q20003K", usdot_number="DOT 3452424"
                )
            ]
        )

        result = build_scan_result(ticket, carrier_usdot="3833757")

        assert result.usdot_number == "3452424"
        assert result.usdot_mismatch is True


class TestUsdotMismatch:
    @pytest.mark.parametrize(
        ("carrier_usdot", "mismatch"),
        [
            ("3452424", False),
            ("USDOT 3452424", False),
            ("3833757", True),
            (None, False),
        ],
    )
    def test_mismatch(self, carrier_usdot, mismatch):
        result = build_scan_result(_california_report(), carrier_usdot=carrier_usdot)

        assert result.usdot_mismatch is mismatch

    def test_no_usdot_on_the_documents_is_not_a_mismatch(self):
        result = build_scan_result(
            ExtractedInspectionDocuments(report_number="X1"), carrier_usdot="3833757"
        )

        assert result.usdot_mismatch is False


class TestReportNumber:
    """The de-dup key is printed twice; a disagreement is resolved and shown."""

    def test_agreeing_printings(self):
        result = build_scan_result(
            ExtractedInspectionDocuments(
                report_number="AR8040001532", barcode_report_number="AR8040001532"
            ),
            carrier_usdot=CARRIER_USDOT,
        )

        assert result.report_number == "AR8040001532"
        assert result.quality_issues == []

    def test_the_barcode_caption_wins_a_disagreement_and_says_so(self):
        # The Idaho report's faded header: 3 read as J.
        result = build_scan_result(
            ExtractedInspectionDocuments(
                report_number="IDJ193006787",
                barcode_report_number="ID3193006787",
                quality_issues=["glare"],
            ),
            carrier_usdot=CARRIER_USDOT,
        )

        assert result.report_number == "ID3193006787"
        assert result.quality_issues[0] == (
            "Report number reads IDJ193006787 at the top and ID3193006787 under "
            "the barcode — check it against the paper"
        )
        assert result.quality_issues[1:] == ["glare"]

    @pytest.mark.parametrize(
        ("header", "caption", "expected"),
        [
            ("ny8l 46000109", None, "NY8L46000109"),
            (None, "NY8L46000109", "NY8L46000109"),
            (None, None, None),
        ],
    )
    def test_either_printing_alone(self, header, caption, expected):
        result = build_scan_result(
            ExtractedInspectionDocuments(
                report_number=header, barcode_report_number=caption
            ),
            carrier_usdot=CARRIER_USDOT,
        )

        assert result.report_number == expected
        assert result.quality_issues == []

    def test_a_whole_barcode_caption_gives_up_its_report_number(self):
        # Caption reads "<USDOT> <state> <report number>".
        result = build_scan_result(
            ExtractedInspectionDocuments(
                report_number="AR8040001532",
                barcode_report_number="3452424 AR AR8040001532",
            ),
            carrier_usdot=CARRIER_USDOT,
        )

        assert result.report_number == "AR8040001532"
        assert result.quality_issues == []

    @pytest.mark.parametrize(
        "misread",
        [
            "3452424ARAR8040001532",
            "01Q20003K",
            "AR12",
            # A letter-prefixed ticket number whose letters are no state.
            "ZZ12345678",
            "AB12345678",
        ],
    )
    def test_what_cannot_be_a_report_number_is_set_aside(self, misread):
        result = build_scan_result(
            ExtractedInspectionDocuments(
                report_number="AR8040001532", barcode_report_number=misread
            ),
            carrier_usdot=CARRIER_USDOT,
        )

        assert result.report_number == "AR8040001532"
        assert result.quality_issues == []

    def test_the_state_falls_back_to_the_report_numbers_prefix(self):
        result = build_scan_result(
            ExtractedInspectionDocuments(report_number="NY8L46000109", state=None),
            carrier_usdot=CARRIER_USDOT,
        )

        assert result.state == "NY"


class TestCombineReadings:
    """Each file is read on its own; the readings become one."""

    def test_a_report_supplies_the_header_even_when_its_ticket_came_first(self):
        ticket = ExtractedInspectionDocuments(
            inspection_date=date(2026, 5, 15),  # a ticket's own date, read as one
            state="NV",
            usdot_number="9999999",
            citations=[ExtractedCitation(citation_number="01Q20003K")],
        )

        combined = combine_readings([ticket, _california_report()])

        assert combined.report_number == "CANC2K010401"
        assert combined.inspection_date == date(2026, 5, 14)
        assert combined.state == "CA"
        assert combined.usdot_number == "3452424"
        # Rows and tickets keep upload order; only the header prefers the report.
        assert [c.citation_number for c in combined.citations] == ["01Q20003K"]

    def test_a_ticket_still_supplies_what_no_report_has(self):
        combined = combine_readings(
            [
                ExtractedInspectionDocuments(
                    inspection_date=date(2026, 5, 5), state="GA"
                ),
                ExtractedInspectionDocuments(
                    citations=[ExtractedCitation(citation_number="E05978688")]
                ),
            ]
        )

        assert (combined.inspection_date, combined.state) == (date(2026, 5, 5), "GA")

    def test_a_report_and_its_ticket(self):
        report = _california_report()
        ticket = ExtractedInspectionDocuments(
            citations=[ExtractedCitation(citation_number="01Q20003K")],
            confidence_score=0.8,
        )

        combined = combine_readings([report, ticket])

        assert combined.report_number == "CANC2K010401"
        assert combined.violations == report.violations
        assert [c.citation_number for c in combined.citations] == ["01Q20003K"]
        assert combined.confidence_score == 0.8  # its least legible file
        assert combined.quality_issues == []

    def test_a_second_page_adds_its_rows_under_the_first_pages_header(self):
        page_one = ExtractedInspectionDocuments(
            report_number="ID3193006787",
            level="I",
            violations=[ExtractedViolation(vio_code="392.2-SLLTL", unit="D")],
            confidence_score=0.9,
        )
        page_two = ExtractedInspectionDocuments(
            violations=[
                ExtractedViolation(vio_code="392.2-SLLTL", unit="D"),  # read twice
                ExtractedViolation(vio_code="393.75A3-TAOL", unit="1", oos=True),
            ],
            hazmat=False,
            confidence_score=0.9,
        )

        combined = combine_readings([page_one, page_two])

        assert combined.report_number == "ID3193006787"
        assert combined.level == "I"
        assert [v.vio_code for v in combined.violations] == [
            "392.2-SLLTL",
            "393.75A3-TAOL",
        ]
        assert combined.hazmat is False

    def test_two_different_reports_are_called_out(self):
        combined = combine_readings(
            [
                ExtractedInspectionDocuments(barcode_report_number="AR8040001532"),
                ExtractedInspectionDocuments(report_number="NY8L46000109"),
            ]
        )

        assert combined.quality_issues == [
            "These files hold more than one report (AR8040001532, NY8L46000109) "
            "— scan one report at a time"
        ]

    def test_hazmat_on_any_page_counts(self):
        combined = combine_readings(
            [
                ExtractedInspectionDocuments(hazmat=False),
                ExtractedInspectionDocuments(hazmat=True),
            ]
        )

        assert combined.hazmat is True


class TestATicketReadAsAReport:
    """How a ticket on its own came back from the model on a real run."""

    def test_its_citation_line_and_number_are_not_report_fields(self):
        reading = ExtractedInspectionDocuments(
            report_number="01Q20003K",
            violations=[ExtractedViolation(citation_number="01Q20003K", unit=None)],
            citations=[ExtractedCitation(citation_number="01Q20003K", state="CA")],
        )

        result = build_scan_result(reading, carrier_usdot=CARRIER_USDOT)

        assert result.report_number is None
        assert result.violations == []
        assert (result.oos_driver, result.oos_vehicle) == (None, None)
        assert [c.citation_number for c in result.citations] == ["01Q20003K"]

    def test_it_does_not_count_as_a_second_report(self):
        combined = combine_readings(
            [
                _california_report(),
                ExtractedInspectionDocuments(
                    report_number="01Q20003K",
                    citations=[ExtractedCitation(citation_number="01Q20003K")],
                ),
            ]
        )

        assert combined.quality_issues == []


class TestPrepareForReading:
    @staticmethod
    def _jpeg(width: int, height: int) -> bytes:
        from io import BytesIO

        from PIL import Image

        out = BytesIO()
        Image.new("RGB", (width, height), "white").save(out, format="JPEG")
        return out.getvalue()

    @staticmethod
    def _size(data: bytes) -> tuple[int, int]:
        from io import BytesIO

        from PIL import Image

        return Image.open(BytesIO(data)).size

    def test_a_narrow_photo_is_enlarged_to_the_read_width(self):
        prepared = prepare_for_reading(self._jpeg(1012, 1280))

        assert self._size(prepared) == (READ_WIDTH_PX, 2590)

    def test_a_large_photo_is_left_at_cores_cap(self):
        prepared = prepare_for_reading(self._jpeg(3072, 4080))

        assert self._size(prepared)[0] == READ_WIDTH_PX

    @pytest.mark.parametrize("data", [b"%PDF-1.3 fake", b"not an image"])
    def test_what_is_not_a_photo_passes_through(self, data):
        assert prepare_for_reading(data) == data

    def test_a_narrow_tall_image_is_not_blown_up(self):
        # 250 bytes; scaled to the read width alone it asked for 2048x512000.
        prepared = prepare_for_reading(self._jpeg(16, 4000))

        assert self._size(prepared) == (40, 10000)


class TestEnlargedSize:
    @pytest.mark.parametrize(
        ("size", "expected"),
        [
            ((1012, 1280), (2048, 2590)),  # the sample photos: to the read width
            ((1030, 1280), (2048, 2545)),
            ((16, 4000), (40, 10000)),  # capped by the factor
            ((1000, 10000), (1095, 10954)),  # capped by the pixel budget
            ((2048, 2900), None),  # already wide enough
            ((3000, 4000), None),
            ((0, 5), None),
        ],
    )
    def test_size(self, size, expected):
        assert enlarged_size(*size) == expected

    @pytest.mark.parametrize(
        "size", [(1, 1), (16, 4000), (1, 100_000), (300, 40_000), (2047, 9000)]
    )
    def test_never_past_either_bound(self, size):
        width, height = size
        result = enlarged_size(width, height)

        if result is not None:
            new_width, new_height = result
            assert new_width <= READ_WIDTH_PX
            assert new_width <= width * MAX_ENLARGE_FACTOR
            assert new_width * new_height <= MAX_READ_PIXELS
