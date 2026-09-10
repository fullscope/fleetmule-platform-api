"""What a compliance reminder says when it fires, and when it says nothing.

The two kinds of preset differ in exactly one way that matters here: a
calendar preset always has something to say, and an expiry-backed one usually
does not. The empty case is the common one and it must send nothing — a
recurring message that arrives regardless is one people stop opening.
"""

from datetime import UTC, datetime, timedelta

import pytest

# The pin window: this repo lands before the fleetmule-core release carrying
# the compliance-reminder catalog. A module-scope import of it is not a skipped
# feature — pytest aborts the *entire run* on a collection error, so nobody
# could run any of the suite until the pin moves.
pytest.importorskip(
    "fleetmule_core.constants.compliance_reminders",
    reason="fleetmule-core pin predates the compliance-reminder catalog",
)

from fleetmule_core.constants.compliance_reminders import BY_ID
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import DocumentStatus, EntityDocument
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.compliance_reminder_sweep import MAX_LISTED, build_reminder

_NOW = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Sweep Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _doc(
    db: AsyncSession,
    *,
    client_id: int,
    doc_type: str,
    expires_in: int,
    anchor: datetime = _NOW,
    **kw,
) -> None:
    """*expires_in* days after *anchor*.

    The anchor is a parameter because the sweep tests inject a fixed ``now``
    while the handler reads the real clock — a fixture anchored to the frozen
    instant would put every document in the past for the handler and skip the
    assertions rather than fail them.
    """
    await EntityDocument(
        client_id=client_id,
        entity_type="vehicle",
        entity_id=1,
        document_type=doc_type,
        expiry_date=anchor + timedelta(days=expires_in),
        status=kw.pop("status", DocumentStatus.valid),
        **kw,
    ).save(db)


async def _permit(db: AsyncSession, *, client_id: int, due_in: int) -> None:
    await VehiclePermit(
        client_id=client_id,
        vehicle_id=1,
        permit_type=PermitType.oregon,
        status=PermitStatus.completed,
        renewal_due_at=datetime.now(UTC) + timedelta(days=due_in),
    ).save(db)


class TestCalendarPresets:
    @pytest.mark.asyncio
    async def test_it_names_the_deadline_and_how_far_off_it_is(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="SW100001")

        result = await build_reminder(
            db,
            preset=BY_ID["ifta_quarterly"],
            client_id=carrier.id,
            lead_days=10,
            now=_NOW,
        )

        # Q1 2026 opens in January; the return is due the last day of April.
        assert result["output_data"]["due_date"] == "2026-04-30"
        assert result["output_data"]["days_until_due"] == 51
        assert "2026-04-30" in result["output_text"]
        assert not result.get("skip_delivery")

    @pytest.mark.asyncio
    async def test_it_always_has_something_to_say(self, db: AsyncSession):
        """A calendar deadline exists whether or not the carrier holds any
        record, so this kind never skips — which is why it is safe to give it
        a real send date rather than a sweep."""
        carrier = await _carrier(db, usdot="SW100002")

        for preset_id in ("ifta_quarterly", "oregon_monthly", "drug_consortium"):
            result = await build_reminder(
                db,
                preset=BY_ID[preset_id],
                client_id=carrier.id,
                lead_days=BY_ID[preset_id].lead_days,
                now=_NOW,
            )
            assert not result.get("skip_delivery"), preset_id
            assert result["notification_dedup_key"], preset_id

    @pytest.mark.asyncio
    async def test_a_zero_lead_preset_names_todays_deadline(self, db: AsyncSession):
        """The message has to name the obligation the send was scheduled for.

        ``drug_consortium`` has no lead time, so every one of its sends lands
        on its own deadline — and the *scheduling* answer to "what is the next
        deadline" excludes today by design, which would put next quarter's
        date in every message it ever sends.
        """
        carrier = await _carrier(db, usdot="SW100006")

        result = await build_reminder(
            db,
            preset=BY_ID["drug_consortium"],
            client_id=carrier.id,
            lead_days=0,
            now=datetime(2026, 4, 1, 9, 0, tzinfo=UTC),
        )

        assert result["output_data"]["due_date"] == "2026-04-01"
        assert result["output_data"]["days_until_due"] == 0
        assert "today" in result["output_text"]
        # And the key names the quarter that deadline belongs to, not the next.
        assert result["notification_dedup_key"].endswith("2026-Q2")

    @pytest.mark.asyncio
    async def test_the_dedup_key_names_the_period_not_the_run(self, db: AsyncSession):
        """Two runs a day apart inside one quarter are the same reminder
        arriving twice, so they must claim the same key."""
        carrier = await _carrier(db, usdot="SW100003")
        preset = BY_ID["ifta_quarterly"]

        first = await build_reminder(
            db, preset=preset, client_id=carrier.id, lead_days=10, now=_NOW
        )
        second = await build_reminder(
            db,
            preset=preset,
            client_id=carrier.id,
            lead_days=10,
            now=_NOW + timedelta(days=1),
        )

        assert first["notification_dedup_key"] == second["notification_dedup_key"]
        assert str(carrier.id) in first["notification_dedup_key"]

    @pytest.mark.asyncio
    async def test_two_carriers_do_not_share_a_key(self, db: AsyncSession):
        """``uq_user_notifications_dedup`` is unique per recipient and one
        user can hold a role at several carriers, so an unscoped key would
        deliver one carrier's reminder and swallow the other's."""
        a = await _carrier(db, usdot="SW100004")
        b = await _carrier(db, usdot="SW100005")
        preset = BY_ID["ifta_quarterly"]

        ka = await build_reminder(
            db, preset=preset, client_id=a.id, lead_days=10, now=_NOW
        )
        kb = await build_reminder(
            db, preset=preset, client_id=b.id, lead_days=10, now=_NOW
        )

        assert ka["notification_dedup_key"] != kb["notification_dedup_key"]


class TestExpiryPresets:
    @pytest.mark.asyncio
    async def test_nothing_expiring_sends_nothing(self, db: AsyncSession):
        """The common case, and the important one."""
        carrier = await _carrier(db, usdot="SW100010")

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert result["skip_delivery"] is True
        # A skip claims no dedup key: nothing releases one, so claiming it here
        # would keep the sweep quiet on the week a policy *did* enter the
        # window.
        assert "notification_dedup_key" not in result

    @pytest.mark.asyncio
    async def test_it_lists_what_is_inside_the_window(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="SW100011")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Cargo insurance certificate",
            expires_in=30,
        )

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert not result.get("skip_delivery")
        assert result["output_data"]["total"] == 1
        assert "Cargo insurance certificate" in result["output_text"]

    @pytest.mark.asyncio
    async def test_it_ignores_what_is_outside_the_window(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="SW100012")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Cargo insurance certificate",
            expires_in=200,
        )

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert result["skip_delivery"] is True

    @pytest.mark.asyncio
    async def test_it_ignores_another_carriers_documents(self, db: AsyncSession):
        """Tenant scope, on the query that builds the message somebody reads."""
        mine = await _carrier(db, usdot="SW100013")
        theirs = await _carrier(db, usdot="SW100014")
        await _doc(
            db,
            client_id=theirs.id,
            doc_type="Cargo insurance certificate",
            expires_in=30,
        )

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=mine.id,
            lead_days=90,
            now=_NOW,
        )

        assert result["skip_delivery"] is True

    @pytest.mark.asyncio
    async def test_it_ignores_a_rejected_document(self, db: AsyncSession):
        """A rejected certificate is not the carrier's cover, so its expiry
        date is not a date anybody should be reminded of — the same rule the
        compliance scan applies."""
        carrier = await _carrier(db, usdot="SW100015")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Cargo insurance certificate",
            expires_in=30,
            status=DocumentStatus.rejected,
        )

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert result["skip_delivery"] is True

    @pytest.mark.asyncio
    async def test_it_matches_a_type_stored_with_different_casing(
        self, db: AsyncSession
    ):
        """``document_type`` is free text that several writers fill, so the
        preset has to match it the way every other reader does — case and
        surrounding padding, which is what ``lower(trim(...))`` normalises.
        A stricter comparison here would be a preset that silently watches
        fewer documents than its description claims."""
        carrier = await _carrier(db, usdot="SW100016")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="  cargo INSURANCE certificate  ",
            expires_in=30,
        )

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert result["output_data"]["total"] == 1

    @pytest.mark.asyncio
    async def test_it_watches_only_its_own_document_types(self, db: AsyncSession):
        """Two document-backed presets share the machinery and must not share
        findings: an inspection certificate is not an insurance policy."""
        carrier = await _carrier(db, usdot="SW100017")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Annual vehicle inspection certificate",
            expires_in=20,
        )

        insurance = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )
        inspection = await build_reminder(
            db,
            preset=BY_ID["annual_inspection"],
            client_id=carrier.id,
            lead_days=45,
            now=_NOW,
        )

        assert insurance["skip_delivery"] is True
        assert inspection["output_data"]["total"] == 1

    @pytest.mark.asyncio
    async def test_a_long_list_says_it_was_truncated(self, db: AsyncSession):
        """A reader who cannot tell a partial list from a complete one treats
        it as complete, so the true total goes in the message and the data,
        not just the rows that fit."""
        carrier = await _carrier(db, usdot="SW100018")
        for day in range(MAX_LISTED + 3):
            await _doc(
                db,
                client_id=carrier.id,
                doc_type="Cargo insurance certificate",
                expires_in=day + 1,
            )

        result = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert result["output_data"]["total"] == MAX_LISTED + 3
        assert result["output_data"]["shown"] == MAX_LISTED
        assert "and 3 more" in result["output_text"]

    @pytest.mark.asyncio
    async def test_permits_come_from_the_renewal_scan(self, db: AsyncSession):
        """Through ``permit_renewal_service`` rather than a second copy of the
        predicate, so "coming up for renewal" has one definition."""
        carrier = await _carrier(db, usdot="SW100019")
        await _permit(db, client_id=carrier.id, due_in=10)

        result = await build_reminder(
            db,
            preset=BY_ID["permit_renewal"],
            client_id=carrier.id,
            lead_days=30,
            now=datetime.now(UTC),
        )

        assert result["output_data"]["total"] == 1

    @pytest.mark.asyncio
    async def test_it_ignores_another_carriers_permits(self, db: AsyncSession):
        """``scan_upcoming_renewals`` scans every carrier by default — its
        original caller is a platform-wide sweep — so the reminder has to pass
        its own scope or it puts another fleet in this carrier's message."""
        mine = await _carrier(db, usdot="SW100020")
        theirs = await _carrier(db, usdot="SW100021")
        await _permit(db, client_id=theirs.id, due_in=10)

        result = await build_reminder(
            db,
            preset=BY_ID["permit_renewal"],
            client_id=mine.id,
            lead_days=30,
            now=datetime.now(UTC),
        )

        assert result["skip_delivery"] is True

    @pytest.mark.asyncio
    async def test_the_key_is_the_iso_week(self, db: AsyncSession):
        """A policy sits inside a ninety-day window for ninety days. A key
        naming the day would announce it ninety times; one naming nothing
        would announce it once in the policy's life."""
        carrier = await _carrier(db, usdot="SW100022")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Cargo insurance certificate",
            expires_in=60,
        )

        same_week = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW + timedelta(days=1),
        )
        next_week = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW + timedelta(days=8),
        )
        first = await build_reminder(
            db,
            preset=BY_ID["insurance_shopping"],
            client_id=carrier.id,
            lead_days=90,
            now=_NOW,
        )

        assert first["notification_dedup_key"] == same_week["notification_dedup_key"]
        assert first["notification_dedup_key"] != next_week["notification_dedup_key"]


class TestTheHandler:
    """The registry entry, driven the way the runner drives it."""

    async def _task(self, db: AsyncSession, carrier_id: int, config: dict):
        task = ScheduledTask(
            client_id=carrier_id,
            name="IFTA",
            task_type=ScheduledTaskType.compliance_reminder,
            schedule_type=ScheduleType.interval,
            status=ScheduledTaskStatus.active,
            config=config,
            is_system=True,
        )
        await task.save(db)
        return task

    @pytest.mark.asyncio
    async def test_it_is_registered_for_its_type(self):
        """The registry is also this app's declaration that it can run these
        rows — core seeds them only for a host that says so — so dropping the
        entry silently unseeds the feature."""
        from src.workers.tasks.automation_runner import AUTOMATION_HANDLERS

        assert ScheduledTaskType.compliance_reminder in AUTOMATION_HANDLERS

    @pytest.mark.asyncio
    async def test_it_reads_the_lead_time_off_the_row(self, db: AsyncSession):
        """Not off the preset. Using the preset here would leave the setup
        page's lead-time field silently doing nothing."""
        from src.workers.tasks.automation_runner import _handle_compliance_reminder

        carrier = await _carrier(db, usdot="SW100030")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Cargo insurance certificate",
            expires_in=60,
            anchor=datetime.now(UTC),
        )
        # The preset's own window is 90 days, which would find this policy.
        narrow = await self._task(
            db, carrier.id, {"preset_id": "insurance_shopping", "lead_days": 30}
        )

        result = await _handle_compliance_reminder(db, narrow, None)

        assert result["skip_delivery"] is True

    @pytest.mark.asyncio
    async def test_an_absent_lead_time_falls_back_to_the_preset(self, db: AsyncSession):
        from src.workers.tasks.automation_runner import _handle_compliance_reminder

        carrier = await _carrier(db, usdot="SW100031")
        await _doc(
            db,
            client_id=carrier.id,
            doc_type="Cargo insurance certificate",
            expires_in=60,
            anchor=datetime.now(UTC),
        )
        task = await self._task(
            db, carrier.id, {"preset_id": "insurance_shopping", "lead_days": None}
        )

        result = await _handle_compliance_reminder(db, task, None)

        assert result["output_data"]["window_days"] == 90
        assert result["output_data"]["total"] == 1

    @pytest.mark.asyncio
    async def test_an_unusable_config_fails_the_run_loudly(self, db: AsyncSession):
        """Raising records a failure somebody can see. Returning a skip would
        leave a reminder that quietly never sends again."""
        from src.workers.tasks.automation_runner import _handle_compliance_reminder

        carrier = await _carrier(db, usdot="SW100032")
        task = await self._task(db, carrier.id, {"preset_id": "retired_preset"})

        with pytest.raises(ValueError, match="unusable config"):
            await _handle_compliance_reminder(db, task, None)
