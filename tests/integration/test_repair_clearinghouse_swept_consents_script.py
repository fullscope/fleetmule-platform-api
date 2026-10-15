"""Integration tests for scripts/repair_clearinghouse_swept_consents.py (B3-01).

Calls ``find_repairs`` / ``apply_repairs`` directly against the suite's SQLite
session, as the other script tests do.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.driver import (
    ClearinghouseQueryType,
    ClearinghouseResult,
    ClearinghouseStatus,
    ClearinghouseSubmissionStatus,
    Driver,
)
from sqlmodel import select

from scripts.repair_clearinghouse_swept_consents import (
    RESUMED_ACTIVITY,
    apply_repairs,
    find_repairs,
)


async def _carrier(db, usdot: str) -> Carrier:
    carrier = Carrier(
        name="Repair Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _driver(db, carrier, *, status, result, query_id=None) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Swept",
        last_name="Driver",
        clearinghouse_query_type=ClearinghouseQueryType.full,
        clearinghouse_status=ClearinghouseStatus(status),
        clearinghouse_submission_status=ClearinghouseSubmissionStatus(status),
        clearinghouse_result=ClearinghouseResult(result) if result else None,
        clearinghouse_query_id=query_id,
        clearinghouse_requested_at=datetime.now(UTC) - timedelta(days=20),
    )
    await driver.save(db)
    return driver


async def _swept(db, driver, query_id: str) -> None:
    await CandidateActivity(
        driver_id=driver.id,
        type="clearinghouse_expired",
        description="Clearinghouse query expired after 7 days without resolution.",
        metadata_={
            "reason": "ttl_expiry",
            "query_id": query_id,
            "previous_status": "consent_requested",
        },
    ).save(db)


class TestFindRepairs:
    async def test_selects_only_error_with_pending_result(self, db):
        carrier = await _carrier(db, "RPR0001")
        swept = await _driver(
            db, carrier, status="error", result="pending", query_id="q"
        )
        await _driver(db, carrier, status="error", result=None)  # a real failure
        await _driver(
            db, carrier, status="consent_requested", result="pending", query_id="w"
        )
        await _driver(
            db, carrier, status="completed", result="not_prohibited", query_id="c"
        )

        plan = await find_repairs(db, client_id=carrier.id)

        assert [d.id for d in plan.drivers] == [swept.id]

    async def test_lists_earlier_swept_queries_as_orphans(self, db):
        """9004's shape: swept, re-run, swept again. The first query is no longer
        on the row, so nothing tracks it."""
        carrier = await _carrier(db, "RPR0002")
        driver = await _driver(
            db, carrier, status="error", result="pending", query_id="q-second"
        )
        await _swept(db, driver, "q-first")
        await _swept(db, driver, "q-second")

        plan = await find_repairs(db, driver_id=driver.id)

        assert [(o.driver_id, o.query_id) for o in plan.orphans] == [
            (driver.id, "q-first")
        ]
        assert plan.orphans[0].cancel_url.endswith("/Query/Delete?queryId=q-first")

    async def test_an_orphan_cancelled_on_the_portal_is_not_listed(self, db):
        carrier = await _carrier(db, "RPR0003")
        driver = await _driver(
            db, carrier, status="error", result="pending", query_id="q-second"
        )
        await _swept(db, driver, "q-first")
        await CandidateActivity(
            driver_id=driver.id,
            type="clearinghouse_query_cancelled",
            description="cancelled on the portal",
            metadata_={"query_id": "q-first", "success": True},
        ).save(db)

        plan = await find_repairs(db, driver_id=driver.id)

        assert plan.orphans == []

    # -- a driver that has moved on since the sweep ----------------------------
    #
    # Swept, then re-run (the old run route had no guard). The current row is a
    # live wait or a finished query — not error + pending — so it is not resumed,
    # but the swept query beside it may still be open at FMCSA.

    async def test_orphan_listed_when_the_rerun_is_waiting(self, db):
        carrier = await _carrier(db, "RPR0005")
        driver = await _driver(
            db, carrier, status="consent_requested", result="pending", query_id="q-2"
        )
        await _swept(db, driver, "q-1")

        plan = await find_repairs(db, client_id=carrier.id)

        assert plan.drivers == []
        assert [(o.driver_id, o.query_id) for o in plan.orphans] == [(driver.id, "q-1")]

    async def test_orphan_listed_when_the_rerun_completed(self, db):
        carrier = await _carrier(db, "RPR0006")
        driver = await _driver(
            db, carrier, status="completed", result="not_prohibited", query_id="q-2"
        )
        await _swept(db, driver, "q-1")

        plan = await find_repairs(db, driver_id=driver.id)

        assert [o.query_id for o in plan.orphans] == ["q-1"]

    async def test_a_swept_query_resolved_later_is_not_listed(self, db):
        """Resumed by this script, then resolved by the poll — closed at FMCSA."""
        carrier = await _carrier(db, "RPR0007")
        driver = await _driver(
            db, carrier, status="completed", result="not_prohibited", query_id="q-2"
        )
        await _swept(db, driver, "q-1")
        await CandidateActivity(
            driver_id=driver.id,
            type="clearinghouse_consent_resolved",
            description="Clearinghouse consent accepted — result: not_prohibited",
            metadata_={"query_id": "q-1", "result": "not_prohibited"},
        ).save(db)

        plan = await find_repairs(db, driver_id=driver.id)

        assert plan.orphans == []

    async def test_client_scope_holds_for_orphans(self, db):
        mine = await _carrier(db, "RPR0008")
        theirs = await _carrier(db, "RPR0009")
        mine_driver = await _driver(
            db, mine, status="completed", result="not_prohibited", query_id="m-2"
        )
        theirs_driver = await _driver(
            db, theirs, status="completed", result="not_prohibited", query_id="t-2"
        )
        await _swept(db, mine_driver, "m-1")
        await _swept(db, theirs_driver, "t-1")

        plan = await find_repairs(db, client_id=mine.id)

        assert [o.query_id for o in plan.orphans] == ["m-1"]

    # -- queries no record names ------------------------------------------------
    #
    # A query replaced without being swept first (a second run during a consent
    # wait) left its id only on the driver row, which the re-run overwrote. No
    # activity names it, so it cannot be listed — only counted.

    async def test_unrecorded_submissions_are_counted(self, db):
        carrier = await _carrier(db, "RPR0010")
        driver = await _driver(
            db, carrier, status="consent_requested", result="pending", query_id="q-3"
        )
        for _ in range(3):  # three consent requests went out
            await CandidateActivity(
                driver_id=driver.id,
                type="clearinghouse_queried",
                description="FMCSA Clearinghouse full check completed",
                metadata_={
                    "query_type": "full",
                    "submission_status": "consent_requested",
                    "result": "pending",
                },
            ).save(db)
        await _swept(db, driver, "q-1")  # one is on record; q-3 is current

        plan = await find_repairs(db, driver_id=driver.id)

        assert [o.query_id for o in plan.orphans] == ["q-1"]
        assert plan.unrecorded == {driver.id: 1}

    async def test_a_limited_cancel_does_not_hide_an_unrecorded_full_query(self, db):
        """The portal-cancel activity is written for limited queries too; its id
        is not one of the driver's full queries."""
        carrier = await _carrier(db, "RPR0011")
        driver = await _driver(
            db, carrier, status="consent_requested", result="pending", query_id="q-2"
        )
        for _ in range(2):  # two full consent requests; q-2 is current
            await CandidateActivity(
                driver_id=driver.id,
                type="clearinghouse_queried",
                description="FMCSA Clearinghouse full check completed",
                metadata_={
                    "query_type": "full",
                    "submission_status": "consent_requested",
                },
            ).save(db)
        await CandidateActivity(
            driver_id=driver.id,
            type="clearinghouse_query_cancelled",
            description="FMCSA Clearinghouse limited query cancelled on the portal",
            metadata_={"query_type": "limited", "query_id": "L-1", "success": True},
        ).save(db)

        plan = await find_repairs(db, driver_id=driver.id)

        assert plan.unrecorded == {driver.id: 1}


class TestApplyRepairs:
    async def test_resumes_tracking_and_notes_it(self, db):
        carrier = await _carrier(db, "RPR0004")
        driver = await _driver(
            db, carrier, status="error", result="pending", query_id="q-open"
        )

        plan = await find_repairs(db, driver_id=driver.id)
        assert await apply_repairs(db, plan.drivers) == 1

        await db.refresh(driver)
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.consent_requested
        )
        assert driver.clearinghouse_status == ClearinghouseStatus.consent_requested
        assert driver.clearinghouse_result == ClearinghouseResult.pending
        assert driver.clearinghouse_query_id == "q-open"
        assert driver.clearinghouse_error_message is None

        notes = (
            await db.exec(
                select(CandidateActivity).where(
                    CandidateActivity.driver_id == driver.id,
                    CandidateActivity.type == RESUMED_ACTIVITY,
                )
            )
        ).all()
        assert len(notes) == 1
        assert notes[0].metadata_["query_id"] == "q-open"

        # A second run finds nothing left to do.
        assert (await find_repairs(db, driver_id=driver.id)).drivers == []
