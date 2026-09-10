"""Naming the unit on a ticket must never mean naming someone else's unit.

The reporter resolves a carrier and a vehicle so the issue reads "Unit 104 @
Acme Trucking" instead of "vehicle #9027 @ carrier #418". Two of its call
sites — inventory fetch and the portal-side paths — iterate units the *portal*
listed, so they carry a VIN and no vehicle id, and a VIN is not ours to search
globally: it identifies a truck, not a truck *of this carrier*. An unscoped
match would print a stranger's unit number into this carrier's ticket body and
its title, which is a cross-tenant disclosure filed as a bug report.

The property under test is therefore about the query, not the answer: without
a carrier there is no lookup at all.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

import pytest

from src.services.permit_linear_service import _load_context


@dataclass
class _Row:
    id: int
    client_id: int
    unit_number: str | None
    vin: str | None


class _Result:
    def __init__(self, row):
        self._row = row

    def scalars(self):
        return self

    def first(self):
        return self._row


class _Session:
    """Records what the lookup asked for. Assert after, never inside.

    ``_load_context`` swallows everything it raises — that is deliberate, a
    ticket is worth filing without a unit number — so an assertion in here
    would be caught and the test would pass on a broken lookup.
    """

    def __init__(self, *, by_id=None, by_query=None):
        self.by_id = by_id
        self.by_query = by_query
        self.statements: list[str] = []
        self.gets: list[tuple] = []

    async def get(self, model, pk):
        self.gets.append((model.__name__, pk))
        if model.__name__ == "Carrier":
            return _Carrier(name="Acme Trucking")
        return self.by_id

    async def execute(self, stmt):
        self.statements.append(str(stmt))
        return _Result(self.by_query)


@dataclass
class _Carrier:
    name: str


@pytest.fixture
def session(monkeypatch):
    """Install a recording session and hand it to the test."""

    def _install(**kwargs) -> _Session:
        db = _Session(**kwargs)

        @asynccontextmanager
        async def _get_async_db():
            yield db

        monkeypatch.setattr("src.workers.async_bridge.get_async_db", _get_async_db)
        return db

    return _install


class TestAVinLookupIsCarrierScoped:
    async def test_no_carrier_means_no_lookup_at_all(self, session):
        db = session(by_query=_Row(id=99, client_id=404, unit_number="8", vin="1FUJ"))

        context = await _load_context(None, None, vin="1FUJ")

        assert db.statements == []
        assert context["unit_number"] is None
        assert context["vehicle_id"] is None
        # The failure is still reported, just unattributed.
        assert context["vin"] == "1FUJ"

    async def test_the_lookup_is_filtered_by_the_carrier(self, session):
        db = session(by_query=_Row(id=42, client_id=7, unit_number="104", vin="1FUJ"))

        context = await _load_context(7, None, vin="1FUJ")

        assert len(db.statements) == 1
        assert "client_id" in db.statements[0]
        assert context["unit_number"] == "104"
        assert context["vehicle_id"] == 42

    async def test_a_stored_vin_that_was_never_normalized_still_matches(self, session):
        """Nothing normalizes `vehicles.vin` on write, so the query does it."""
        db = session(by_query=_Row(id=42, client_id=7, unit_number="104", vin="1FUJ"))

        await _load_context(7, None, vin="1fuj ")

        assert "upper(trim(" in db.statements[0].lower()


class TestTheVehicleIdPathIsScopedToo:
    async def test_a_row_from_another_carrier_is_not_named(self, session):
        db = session(by_id=_Row(id=42, client_id=404, unit_number="104", vin="1FUJ"))

        context = await _load_context(7, 42)

        assert db.gets  # it did look
        assert context["unit_number"] is None
        assert context["vehicle_id"] == 42  # what the caller passed, unchanged

    async def test_the_carriers_own_row_is_named(self, session):
        session(by_id=_Row(id=42, client_id=7, unit_number="104", vin="1FUJ"))

        context = await _load_context(7, 42)

        assert context["unit_number"] == "104"
        assert context["carrier_name"] == "Acme Trucking"
