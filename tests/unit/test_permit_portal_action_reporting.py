"""Every portal action files a ticket when the portal breaks it.

Four actions — add vehicle, remove vehicle, list vehicles, sync inventory —
shipped with no route to Linear at all. A carrier's "Remove from portal" could
fail on every attempt and the only trace was a CloudWatch line nobody reads.
These tests pin the route, and pin the two things that make the resulting
tickets useful rather than merely present: each action carries its own
``operation`` label (so a failed removal is never recorded as another
occurrence of a failed get-permit on the same vehicle), and the unit is named
by VIN.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from src.workers.tasks import permit_sync


@pytest.fixture
def reported(monkeypatch) -> AsyncMock:
    """Capture what the actions send to the dev-alert funnel."""
    mock = AsyncMock()
    monkeypatch.setattr(
        "src.services.permit_dev_alert_service.report_permit_failure", mock
    )
    return mock


class _Summary:
    """Stand in for a `PermitFailureSummary`."""

    def __init__(self, category="portal_unavailable", detail="The portal stalled."):
        self.category = category
        self.detail = detail


class TestTheReporterCarriesTheActionsContext:
    async def test_it_labels_the_operation_per_action(self, reported):
        report = permit_sync._failure_reporter(
            source="remove_vehicle",
            operation="Remove vehicle from portal",
            permit_type="oregon",
            carrier_id=7,
            vin="1FUJA6CK",
            user_id=88,
        )

        await report(_Summary())

        kwargs = reported.await_args.kwargs
        assert kwargs["source"] == "remove_vehicle"
        assert kwargs["operation"] == "Remove vehicle from portal"
        assert kwargs["portal"] == "oregon"
        assert kwargs["carrier_id"] == 7
        assert kwargs["vin"] == "1FUJA6CK"
        assert kwargs["user_id"] == 88

    async def test_distinct_actions_never_share_a_dedup_identity(self, reported):
        """`operation` is hashed into the fingerprint — same unit, two bugs."""
        for source, operation in (
            ("add_vehicle", "Add vehicle to portal"),
            ("remove_vehicle", "Remove vehicle from portal"),
            ("list_vehicles", "List portal vehicles"),
            ("sync_inventory", "Sync permit inventory"),
        ):
            report = permit_sync._failure_reporter(
                source=source,
                operation=operation,
                permit_type="oregon",
                carrier_id=7,
                vin="1FUJA6CK",
            )
            await report(_Summary())

        operations = [c.kwargs["operation"] for c in reported.await_args_list]
        assert len(set(operations)) == 4

    async def test_an_explicit_message_wins_over_the_summary_detail(self, reported):
        """`op_result.message` is the sentence the operator actually saw."""
        report = permit_sync._failure_reporter(
            source="add_vehicle",
            operation="Add vehicle to portal",
            permit_type="kentucky",
            carrier_id=7,
        )

        await report(_Summary(detail="generic"), "The VIN was rejected by KYU.")

        assert reported.await_args.kwargs["error_message"] == (
            "The VIN was rejected by KYU."
        )

    async def test_an_unclassified_failure_still_reports(self, reported):
        """No summary means an unexpected crash — never suppress that one."""
        report = permit_sync._failure_reporter(
            source="list_vehicles",
            operation="List portal vehicles",
            permit_type="oregon",
            carrier_id=7,
        )

        await report(None, "Portal login failed: connection reset")

        kwargs = reported.await_args.kwargs
        assert kwargs["summary"] is None
        assert kwargs["error_message"] == "Portal login failed: connection reset"


class TestReportingNeverBreaksTheAction:
    async def test_a_funnel_that_explodes_is_swallowed(self, monkeypatch):
        """A removal is irreversible — reporting must not turn it into an error."""

        async def _boom(*_args, **_kwargs):
            raise RuntimeError("the whole alerting stack is down")

        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure", _boom
        )

        report = permit_sync._failure_reporter(
            source="remove_vehicle",
            operation="Remove vehicle from portal",
            permit_type="oregon",
            carrier_id=7,
            vin="1FUJA6CK",
        )

        await report(_Summary())


class TestSetupProblemsAreNotEngineeringsProblem:
    """The carrier's own configuration is theirs to fix, not a bug to file."""

    @pytest.mark.parametrize(
        "impl",
        [
            "_sync_inventory",
            "_list_vehicles_browser",
            "_add_vehicle",
            "_remove_vehicle",
        ],
    )
    def test_the_no_config_exits_do_not_report(self, impl):
        import ast
        import inspect
        import textwrap

        source = textwrap.dedent(inspect.getsource(getattr(permit_sync, impl)))
        tree = ast.parse(source)

        # Every early return whose payload names a setup problem must come
        # before the reporter is even bound — the binding is the marker for
        # "from here on, a failure is the portal's, not the carrier's".
        setup_markers = (
            "No active permit config",
            "No portal login found",
            "No client for",
        )
        reporter_line = next(
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_failure_reporter"
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Return) or node.value is None:
                continue
            payload = ast.unparse(node.value)
            if any(marker in payload for marker in setup_markers):
                assert node.lineno < reporter_line, (
                    f"{impl} reports a setup problem to engineering at line "
                    f"{node.lineno}; that is the carrier's config to fix."
                )
