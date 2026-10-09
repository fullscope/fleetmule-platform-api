"""Integration tests for the carrier-scoped contact resolver — the helper
that backs the one-contact-per-(carrier, email-or-phone) invariant.

These exercise the resolver against a real SQLite session (not mocks) so the
OR'd query, phone normalization, and carrier scoping are verified end-to-end.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.uc_contact import UcContact
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.contact_resolver import (
    find_contact_for_carrier,
    find_driver_contact_for_carrier,
    find_driver_for_phone,
    find_or_create_contact,
    normalize_phone,
    phone_match_digits,
)


async def _make_contact(
    db: AsyncSession,
    *,
    carrier_id: int | None = None,
    email: str | None = None,
    phone_number: str | None = None,
    driver_id: int | None = None,
    is_guest: bool = False,
) -> UcContact:
    contact = UcContact(
        carrier_id=carrier_id,
        email=email,
        phone_number=phone_number,
        driver_id=driver_id,
        is_guest=is_guest,
    )
    await contact.save(db)
    return contact


class TestFindContactForCarrier:
    async def test_finds_by_email_within_carrier_scope(self, db: AsyncSession):
        await _make_contact(db, carrier_id=1, email="a@x.com")
        found = await find_contact_for_carrier(
            db, carrier_id=1, email="a@x.com", phone_number=None
        )
        assert found is not None
        assert found.email == "a@x.com"

    async def test_finds_by_phone_when_only_email_known_on_existing(
        self, db: AsyncSession
    ):
        """Existing contact has email but no phone; an inbound on the phone
        channel that also knows the matching email should reuse the row."""
        existing = await _make_contact(db, carrier_id=1, email="a@x.com")
        found = await find_contact_for_carrier(
            db,
            carrier_id=1,
            email="a@x.com",
            phone_number="+15550001111",
        )
        assert found is not None
        assert found.id == existing.id

    async def test_carrier_scope_isolates(self, db: AsyncSession):
        """A row with the same identifier under a different carrier is not
        returned — each carrier owns its own contact namespace."""
        await _make_contact(db, carrier_id=1, email="a@x.com")
        found = await find_contact_for_carrier(
            db, carrier_id=2, email="a@x.com", phone_number=None
        )
        assert found is None

    async def test_unscoped_default_returns_only_guests(self, db: AsyncSession):
        """Default mode with carrier_id=None returns only carrier-less guests —
        admin-driven contact / conversation creation paths rely on this so a
        new guest doesn't accidentally collide with a carrier-claimed row."""
        await _make_contact(db, carrier_id=None, email="g@x.com", is_guest=True)
        await _make_contact(db, carrier_id=1, email="g@x.com", is_guest=False)
        found = await find_contact_for_carrier(
            db, carrier_id=None, email="g@x.com", phone_number=None
        )
        assert found is not None
        assert found.carrier_id is None

    async def test_global_lookup_returns_carrier_claimed_when_no_guest(
        self, db: AsyncSession
    ):
        """global_lookup=True is what the inbound-webhook path uses on the
        platform primary inbox: a call/email landing on the shared number
        should reuse the carrier's existing contact rather than spawn a guest."""
        existing = await _make_contact(
            db, carrier_id=1, phone_number="+15555550100", is_guest=False
        )
        found = await find_contact_for_carrier(
            db,
            carrier_id=None,
            email=None,
            phone_number="+15555550100",
            global_lookup=True,
        )
        assert found is not None
        assert found.id == existing.id
        assert found.carrier_id == 1

    async def test_global_lookup_prefers_oldest_when_multiple_carriers_claim(
        self, db: AsyncSession
    ):
        """Two carriers both claim the same phone — return the older row so
        routing is deterministic across calls."""
        older = await _make_contact(db, carrier_id=1, phone_number="+15555550100")
        await _make_contact(db, carrier_id=2, phone_number="+15555550100")
        found = await find_contact_for_carrier(
            db,
            carrier_id=None,
            email=None,
            phone_number="+15555550100",
            global_lookup=True,
        )
        assert found is not None
        assert found.id == older.id

    async def test_global_lookup_ignored_when_carrier_id_set(self, db: AsyncSession):
        """``global_lookup`` only relaxes the carrier_id=None scope — a scoped
        lookup against carrier 2 must not leak in carrier 1's contact."""
        await _make_contact(db, carrier_id=1, phone_number="+15555550100")
        found = await find_contact_for_carrier(
            db,
            carrier_id=2,
            email=None,
            phone_number="+15555550100",
            global_lookup=True,
        )
        assert found is None

    async def test_phone_normalized_before_lookup(self, db: AsyncSession):
        """A 10-digit US number on input matches an E.164-stored row."""
        await _make_contact(db, carrier_id=1, phone_number="+15555550100")
        found = await find_contact_for_carrier(
            db, carrier_id=1, email=None, phone_number="5555550100"
        )
        assert found is not None
        assert found.phone_number == "+15555550100"

    async def test_email_case_insensitive(self, db: AsyncSession):
        await _make_contact(db, carrier_id=1, email="Mixed@Case.com")
        found = await find_contact_for_carrier(
            db, carrier_id=1, email="mixed@case.com", phone_number=None
        )
        assert found is not None

    async def test_no_identifiers_returns_none(self, db: AsyncSession):
        """No email/phone/telegram → returns None rather than the first row."""
        await _make_contact(db, carrier_id=1, email="a@x.com")
        assert (
            await find_contact_for_carrier(
                db, carrier_id=1, email=None, phone_number=None
            )
            is None
        )


class TestFindDriverContactForCarrier:
    async def test_finds_existing_driver_contact(self, db: AsyncSession):
        existing = await _make_contact(db, carrier_id=1, driver_id=42)
        found = await find_driver_contact_for_carrier(db, carrier_id=1, driver_id=42)
        assert found is not None
        assert found.id == existing.id

    async def test_returns_none_when_driver_unattached(self, db: AsyncSession):
        await _make_contact(db, carrier_id=1, driver_id=42)
        found = await find_driver_contact_for_carrier(db, carrier_id=1, driver_id=99)
        assert found is None


class TestNormalizePhone:
    def test_us_ten_digits(self):
        assert normalize_phone("5555550100") == "+15555550100"

    def test_already_e164(self):
        assert normalize_phone("+15555550100") == "+15555550100"

    def test_strips_whitespace(self):
        assert normalize_phone("  +1 555 555 0100 ") == "+15555550100"

    def test_none_passes_through(self):
        assert normalize_phone(None) is None
        assert normalize_phone("") is None


async def _make_driver(
    db: AsyncSession,
    *,
    carrier_id: int,
    phone: str | None,
    first_name: str = "Test",
    archived: bool = False,
) -> Driver:
    driver = Driver(
        first_name=first_name,
        last_name="Driver",
        client_id=carrier_id,
        phone=phone,
        status=DriverStatus.archived if archived else DriverStatus.lead,
    )
    await driver.save(db)
    return driver


class TestPhoneMatchDigits:
    def test_nanp_number_yields_both_country_code_forms(self):
        """The reported bug: the driver row holds the national number and the
        inbound message carries +1, and those are one person."""
        assert phone_match_digits("+13479682822") == {"13479682822", "3479682822"}
        assert phone_match_digits("3479682822") == {"13479682822", "3479682822"}

    def test_separators_do_not_change_the_digits(self):
        assert phone_match_digits("(347) 968-2822") == phone_match_digits(
            "+1 347 968 2822"
        )

    def test_international_number_keeps_every_digit(self):
        """Stripping a leading digit off a non-NANP number would match a
        different subscriber, so only the exact digits are returned."""
        assert phone_match_digits("+442071838750") == {"442071838750"}

    def test_unusable_input_yields_nothing(self):
        assert phone_match_digits(None) == set()
        assert phone_match_digits("   ") == set()


class TestFindDriverForPhone:
    async def test_finds_driver_stored_without_country_code(self, db: AsyncSession):
        """The exact reported case."""
        driver = await _make_driver(db, carrier_id=1, phone="3479682822")
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )
        assert found is not None
        assert found.id == driver.id

    async def test_finds_driver_stored_with_formatting(self, db: AsyncSession):
        driver = await _make_driver(db, carrier_id=1, phone="(212) 555-0100")
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+12125550100"
        )
        assert found is not None
        assert found.id == driver.id

    async def test_finds_driver_when_the_contact_side_lacks_the_country_code(
        self, db: AsyncSession
    ):
        driver = await _make_driver(db, carrier_id=1, phone="+13479682822")
        found = await find_driver_for_phone(db, carrier_id=1, phone_number="3479682822")
        assert found is not None
        assert found.id == driver.id

    async def test_carrier_scope_isolates(self, db: AsyncSession):
        """Another carrier's driver with the same number is never returned —
        that would link one carrier's thread to another carrier's driver."""
        await _make_driver(db, carrier_id=2, phone="3479682822")
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )
        assert found is None

    async def test_ambiguous_match_links_nothing(self, db: AsyncSession):
        """Two drivers on one number is a data question; picking one would
        misattribute the conversation."""
        await _make_driver(db, carrier_id=1, phone="4155550000", first_name="A")
        await _make_driver(db, carrier_id=1, phone="+14155550000", first_name="B")
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+14155550000"
        )
        assert found is None

    async def test_rehire_links_the_driver_still_on_the_roster(self, db: AsyncSession):
        """A rehire leaves the archived row beside the new one. Reading that
        pair as ambiguous would refuse to link the person who just texted in."""
        await _make_driver(
            db,
            carrier_id=1,
            phone="3479682822",
            first_name="Archived",
            archived=True,
        )
        rehired = await _make_driver(
            db, carrier_id=1, phone="+13479682822", first_name="Rehired"
        )
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )
        assert found is not None
        assert found.id == rehired.id

    async def test_archived_driver_still_links_when_it_is_the_only_match(
        self, db: AsyncSession
    ):
        """A former driver is still that person — declining here would turn
        them into a stranger and drop their history off the thread."""
        archived = await _make_driver(
            db,
            carrier_id=1,
            phone="2125550100",
            archived=True,
        )
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+12125550100"
        )
        assert found is not None
        assert found.id == archived.id

    async def test_two_drivers_on_the_roster_remain_ambiguous(self, db: AsyncSession):
        """The roster preference must not paper over genuine ambiguity."""
        await _make_driver(db, carrier_id=1, phone="4155550000", first_name="A")
        await _make_driver(db, carrier_id=1, phone="+14155550000", first_name="B")
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+14155550000"
        )
        assert found is None

    async def test_two_archived_drivers_remain_ambiguous(self, db: AsyncSession):
        await _make_driver(
            db, carrier_id=1, phone="5105550000", first_name="A", archived=True
        )
        await _make_driver(
            db, carrier_id=1, phone="+15105550000", first_name="B", archived=True
        )
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+15105550000"
        )
        assert found is None

    async def test_no_match_returns_none(self, db: AsyncSession):
        await _make_driver(db, carrier_id=1, phone="3479682822")
        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+15005550123"
        )
        assert found is None

    async def test_driver_without_a_phone_is_not_matched(self, db: AsyncSession):
        await _make_driver(db, carrier_id=1, phone=None)
        found = await find_driver_for_phone(db, carrier_id=1, phone_number="")
        assert found is None


class TestFindContactByPhoneAcrossFormats:
    async def test_finds_contact_stored_without_country_code(self, db: AsyncSession):
        """Rows written raw by paths that skipped normalization are still
        found, instead of a duplicate being created for the same person."""
        existing = await _make_contact(db, carrier_id=1, phone_number="3479682822")
        found = await find_contact_for_carrier(
            db, carrier_id=1, phone_number="+13479682822"
        )
        assert found is not None
        assert found.id == existing.id

    async def test_finds_contact_stored_with_formatting(self, db: AsyncSession):
        existing = await _make_contact(db, carrier_id=1, phone_number="(347) 968-2822")
        found = await find_contact_for_carrier(
            db, carrier_id=1, phone_number="+13479682822"
        )
        assert found is not None
        assert found.id == existing.id

    async def test_a_different_number_still_does_not_match(self, db: AsyncSession):
        await _make_contact(db, carrier_id=1, phone_number="3479682822")
        found = await find_contact_for_carrier(
            db, carrier_id=1, phone_number="+13479682823"
        )
        assert found is None


class TestFindOrCreateContactChannelAddress:
    """The address entered for the channel is the one the contact holds."""

    async def test_email_send_never_reuses_a_contact_holding_another_email(
        self, db: AsyncSession
    ):
        holder = await _make_contact(
            db, carrier_id=1, email="old@x.com", phone_number="+15555550100"
        )
        contact = await find_or_create_contact(
            db,
            email="new@x.com",
            phone_number="+15555550100",
            name=None,
            carrier_id=1,
            channel="email",
        )
        assert contact.id != holder.id
        assert contact.email == "new@x.com"
        # The phone stays with the contact that already answers to it.
        assert contact.phone_number is None

    async def test_email_send_fills_the_email_of_a_phone_only_contact(
        self, db: AsyncSession
    ):
        holder = await _make_contact(db, carrier_id=1, phone_number="+15555550100")
        contact = await find_or_create_contact(
            db,
            email="new@x.com",
            phone_number="+15555550100",
            name=None,
            carrier_id=1,
            channel="email",
        )
        assert contact.id == holder.id
        assert contact.email == "new@x.com"

    async def test_unknown_channel_is_refused(self, db: AsyncSession):
        with pytest.raises(ValueError):
            await find_or_create_contact(
                db,
                email="a@x.com",
                phone_number=None,
                name=None,
                carrier_id=1,
                channel="telegram",
            )


class TestFindDriverForPhoneFollowsMerges:
    async def _merged(self, db, duplicate: Driver, into: Driver) -> None:
        duplicate.merged_into_driver_id = into.id
        duplicate.status = DriverStatus.archived
        await duplicate.save(db)

    async def test_merged_away_drivers_phone_resolves_to_the_survivor(
        self, db: AsyncSession
    ):
        survivor = await _make_driver(db, carrier_id=1, phone="+12125550199")
        duplicate = await _make_driver(db, carrier_id=1, phone="3479682822")
        await self._merged(db, duplicate, survivor)

        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )

        assert found is not None
        assert found.id == survivor.id

    async def test_a_chain_is_followed_to_its_end(self, db: AsyncSession):
        last = await _make_driver(db, carrier_id=1, phone=None)
        middle = await _make_driver(db, carrier_id=1, phone=None)
        first = await _make_driver(db, carrier_id=1, phone="3479682822")
        await self._merged(db, middle, last)
        await self._merged(db, first, middle)

        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )

        assert found is not None
        assert found.id == last.id

    async def test_duplicate_and_survivor_on_one_number_are_one_match(
        self, db: AsyncSession
    ):
        survivor = await _make_driver(db, carrier_id=1, phone="+13479682822")
        duplicate = await _make_driver(db, carrier_id=1, phone="3479682822")
        await self._merged(db, duplicate, survivor)

        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )

        assert found is not None
        assert found.id == survivor.id

    async def test_a_looping_chain_links_nothing(self, db: AsyncSession):
        one = await _make_driver(db, carrier_id=1, phone="3479682822")
        two = await _make_driver(db, carrier_id=1, phone=None)
        await self._merged(db, one, two)
        await self._merged(db, two, one)

        found = await find_driver_for_phone(
            db, carrier_id=1, phone_number="+13479682822"
        )

        assert found is None
