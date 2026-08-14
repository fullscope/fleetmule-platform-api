"""Reading the loss's own facts out of an extracted-field dict.

Pure functions over a dict — no database, no model call. What they are guarding
is the difference between an incident record a claims manager can work from and
one that says "a collision happened somewhere on some day".
"""

from datetime import UTC, date, datetime
from decimal import Decimal

from fleetmule_core.models.incident import (
    DriverCondition,
    Incident,
    IncidentSeverity,
    IncidentTimezone,
    MatterType,
    OtherParticipantCondition,
    VehicleCondition,
)

from src.services.autopilot import incident_details

_FALLBACK = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)


def _incident(**overrides) -> Incident:
    return Incident(
        client_id=1,
        incident_number="INC-1",
        incident_datetime=_FALLBACK,
        **overrides,
    )


class TestWhenItHappened:
    def test_a_stated_time_and_zone_become_a_real_instant(self):
        # 09:10 on 31 July is EDT, not EST — an hour that a fixed -5 offset
        # would get wrong for every summer accident.
        moment, zone = incident_details.resolve_incident_moment(
            {"incident_time": "09:10", "timezone": "EDT"},
            incident_date=date(2026, 7, 31),
            fallback=_FALLBACK,
        )
        assert moment == datetime(2026, 7, 31, 13, 10, tzinfo=UTC)
        # The column stores the region, so the daylight form collapses onto it.
        assert zone is IncidentTimezone.EST

    def test_a_winter_date_in_the_same_zone_shifts_the_other_way(self):
        moment, _zone = incident_details.resolve_incident_moment(
            {"incident_time": "09:10", "timezone": "EST"},
            incident_date=date(2026, 1, 15),
            fallback=_FALLBACK,
        )
        assert moment == datetime(2026, 1, 15, 14, 10, tzinfo=UTC)

    def test_a_twelve_hour_clock_is_read(self):
        moment, _zone = incident_details.resolve_incident_moment(
            {"incident_time": "2:45 PM", "timezone": "PST"},
            incident_date=date(2026, 3, 2),
            fallback=_FALLBACK,
        )
        assert moment.astimezone(UTC).hour == 22  # 14:45 PST → 22:45 UTC

    def test_a_date_with_no_time_stays_midnight(self):
        moment, zone = incident_details.resolve_incident_moment(
            {}, incident_date=date(2026, 7, 31), fallback=_FALLBACK
        )
        # Inventing a time of day would make an unknown look like a reading.
        assert moment == datetime(2026, 7, 31, 0, 0, tzinfo=UTC)
        assert zone is None

    def test_a_time_with_no_zone_is_read_as_utc_and_says_so(self):
        moment, zone = incident_details.resolve_incident_moment(
            {"incident_time": "09:10"},
            incident_date=date(2026, 7, 31),
            fallback=_FALLBACK,
        )
        assert moment == datetime(2026, 7, 31, 9, 10, tzinfo=UTC)
        # None, not a guess — nothing downstream may claim to know the zone.
        assert zone is None

    def test_no_date_falls_back_to_the_message(self):
        moment, _zone = incident_details.resolve_incident_moment(
            {"incident_time": "09:10"}, incident_date=None, fallback=_FALLBACK
        )
        assert moment == _FALLBACK

    def test_unreadable_time_does_not_raise(self):
        moment, _zone = incident_details.resolve_incident_moment(
            {"incident_time": "sometime that morning"},
            incident_date=date(2026, 7, 31),
            fallback=_FALLBACK,
        )
        assert moment == datetime(2026, 7, 31, 0, 0, tzinfo=UTC)


class TestWhereItHappened:
    def test_a_full_state_name_is_kept(self):
        assert incident_details.normalize_state("California") == "California"

    def test_an_abbreviation_becomes_the_full_name(self):
        # The Incident drawer's state picker offers full names; an abbreviation
        # saved here renders as an empty select.
        assert incident_details.normalize_state("ca") == "California"

    def test_a_non_us_place_is_kept_verbatim(self):
        assert incident_details.normalize_state("Ontario") == "Ontario"

    def test_location_line_joins_the_parts_it_has(self):
        line = incident_details.location_line(
            {"location": "3JVV+VWF", "city": "Tulare", "state": "California"}
        )
        assert line == "3JVV+VWF, Tulare, California"

    def test_location_line_is_none_when_nothing_is_known(self):
        assert incident_details.location_line({"claim_number": "X"}) is None


class TestConditions:
    def test_the_enum_value_itself_is_accepted(self):
        assert (
            incident_details.vehicle_condition("total_loss")
            is VehicleCondition.total_loss
        )

    def test_an_explicit_negative_reads_as_no_damage(self):
        # "N/A" against a damage question is an answer, not silence.
        for phrasing in ("N/A", "none", "no", "not damaged"):
            assert (
                incident_details.vehicle_condition(phrasing)
                is VehicleCondition.no_damage
            ), phrasing

    def test_silence_stays_silence(self):
        assert incident_details.vehicle_condition(None) is None
        assert incident_details.vehicle_condition("") is None
        assert incident_details.vehicle_condition("who knows") is None

    def test_driver_phrasings(self):
        assert (
            incident_details.driver_condition("no injuries")
            is DriverCondition.good_no_injuries
        )
        assert incident_details.driver_condition("fatal") is DriverCondition.fatality

    def test_other_participant_spans_damage_and_injury(self):
        assert (
            incident_details.other_participant_condition("hospitalized")
            is OtherParticipantCondition.injured_hospitalized
        )
        assert (
            incident_details.other_participant_condition("totaled")
            is OtherParticipantCondition.total_loss
        )


class TestSeverity:
    def test_a_fatality_outranks_everything(self):
        severity = incident_details.severity_from(
            {"driver_condition": "fatality"}, matter_type=None, amount=None
        )
        assert severity is IncidentSeverity.critical

    def test_an_injury_is_major_without_any_amount(self):
        severity = incident_details.severity_from(
            {"other_party_condition": "injured_hospitalized"},
            matter_type=None,
            amount=None,
        )
        assert severity is IncidentSeverity.major

    def test_a_large_demand_still_raises_it(self):
        severity = incident_details.severity_from(
            {}, matter_type=None, amount=Decimal("250000")
        )
        assert severity is IncidentSeverity.major

    def test_an_ordinary_claim_opens_moderate(self):
        severity = incident_details.severity_from(
            {"driver_condition": "good_no_injuries"},
            matter_type=MatterType.auto_liability,
            amount=Decimal("4000"),
        )
        assert severity is IncidentSeverity.moderate


class TestCargo:
    def test_a_named_commodity_wins(self):
        assert (
            incident_details.cargo_type({"cargo_present": True, "cargo_type": "paint"})
            == "paint"
        )

    def test_confirmed_but_unnamed_freight_is_marked_not_blank(self):
        # "Cargo: yes" with no commodity is the common shape of a driver's own
        # report. A blank there is indistinguishable from nobody asking.
        assert (
            incident_details.cargo_type({"cargo_present": True})
            == incident_details.CARGO_TYPE_UNSPECIFIED
        )

    def test_a_damage_answer_implies_freight_was_aboard(self):
        assert (
            incident_details.cargo_type({"cargo_condition": "no_damage"})
            == incident_details.CARGO_TYPE_UNSPECIFIED
        )

    def test_an_empty_trailer_gets_nothing(self):
        assert incident_details.cargo_type({"cargo_present": False}) is None
        assert incident_details.cargo_type({}) is None


class TestApplyingToTheIncident:
    def test_fills_every_blank_it_can(self):
        incident = _incident()
        changed = incident_details.apply_incident_details(
            incident,
            {
                "location": "3JVV+VWF",
                "city": "Tulare",
                "state": "California",
                "cargo_present": True,
                "cargo_condition": "N/A",
                "driver_condition": "good_no_injuries",
            },
        )
        assert incident.location == "3JVV+VWF"
        assert incident.city == "Tulare"
        assert incident.state == "California"
        assert incident.cargo_type == incident_details.CARGO_TYPE_UNSPECIFIED
        assert incident.cargo_condition is VehicleCondition.no_damage
        assert incident.driver_condition is DriverCondition.good_no_injuries
        assert set(changed) >= {"location", "city", "state", "cargo_type"}

    def test_never_overwrites_what_is_already_there(self):
        incident = _incident(location="I-5 MM 214", city="Fresno")
        changed = incident_details.apply_incident_details(
            incident, {"location": "somewhere near Tulare", "city": "Tulare"}
        )
        # An operator who corrected a field by hand must not have to do it
        # twice, and the earlier message was closer to the event.
        assert incident.location == "I-5 MM 214"
        assert incident.city == "Fresno"
        assert changed == []

    def test_a_cargo_owner_name_turns_on_the_block_that_shows_it(self):
        incident = _incident()
        incident_details.apply_incident_details(
            incident, {"cargo_owner_name": "Sysco Foods"}
        )
        assert incident.cargo_owner_name == "Sysco Foods"
        # Without the flag the drawer never renders the owner block at all.
        assert incident.describe_cargo_owner is True

    def test_nothing_extractable_changes_nothing(self):
        incident = _incident()
        assert incident_details.apply_incident_details(incident, {}) == []

    def test_long_values_are_clipped_to_the_column(self):
        incident = _incident()
        incident_details.apply_incident_details(incident, {"city": "x" * 400})
        assert len(incident.city) == 100


class TestOtherParticipant:
    def test_a_described_third_party_becomes_a_row(self):
        participant = incident_details.other_participant_from(
            {
                "other_party_description": "2019 Honda Civic",
                "other_party_condition": "total_loss",
                "other_party_owner_name": "J. Vasquez",
                "other_party_owner_phone": "555-0100",
            },
            incident_id=7,
        )
        assert participant is not None
        assert participant.incident_id == 7
        assert participant.asset_description == "2019 Honda Civic"
        assert participant.condition is OtherParticipantCondition.total_loss
        assert participant.describe_owner is True
        assert participant.owner_phone == "555-0100"

    def test_a_condition_with_nothing_it_belongs_to_is_dropped(self):
        # An empty row on the Other Participants list reads as "somebody else
        # was involved and we know nothing about them" — worse than a blank.
        assert (
            incident_details.other_participant_from(
                {"other_party_condition": "total_loss"}, incident_id=7
            )
            is None
        )


class TestSeverityOnlyEverRises:
    def test_a_worse_reading_replaces_the_one_on_file(self):
        incident = _incident(severity=IncidentSeverity.moderate)
        assert incident_details.escalate_severity(incident, IncidentSeverity.critical)
        assert incident.severity is IncidentSeverity.critical

    def test_a_calmer_later_summary_cannot_downgrade_a_crash(self):
        incident = _incident(severity=IncidentSeverity.major)
        assert not incident_details.escalate_severity(
            incident, IncidentSeverity.moderate
        )
        assert incident.severity is IncidentSeverity.major

    def test_the_same_reading_is_not_a_change(self):
        incident = _incident(severity=IncidentSeverity.major)
        assert not incident_details.escalate_severity(incident, IncidentSeverity.major)
