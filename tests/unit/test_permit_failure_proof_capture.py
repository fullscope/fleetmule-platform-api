"""A failure that captured a screenshot must not file a ticket without one.

Most portal failure branches classify what went wrong and return a summary;
only a handful also thread ``screenshot_bytes`` back out. That is why tickets
kept saying "no screenshot was captured" for runs where a browser had been
open the whole time and several pages had been photographed. Rather than
teaching every branch to carry the image, ``_save_failure_proof`` reads it
back off the capture scope the task opened. These tests pin that.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.permits.failure_capture import (
    capture_permit_run,
    record_screenshot,
)


@pytest.fixture
def s3_and_db():
    """Stand S3 + the document write up, and report what was uploaded."""
    uploaded: dict = {}
    mock_s3 = MagicMock()

    def capture_upload(file_content, object_name, content_type):
        uploaded["bytes"] = file_content
        uploaded["key"] = object_name
        uploaded["content_type"] = content_type
        return True

    mock_s3.upload_file.side_effect = capture_upload
    mock_s3.get_presigned_download_url.return_value = "https://s3/failure.png"

    mock_doc = MagicMock()
    mock_doc.id = 77
    mock_doc.save = AsyncMock()
    mock_file = MagicMock()
    mock_file.save = AsyncMock()

    @asynccontextmanager
    async def mock_get_async_db():
        yield AsyncMock()

    with (
        patch("src.workers.tasks.permit_automation.get_async_db", mock_get_async_db),
        patch("fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3),
        patch("fleetmule_core.models.document.EntityDocument", return_value=mock_doc),
        patch(
            "fleetmule_core.models.document.EntityDocumentFile", return_value=mock_file
        ),
        # The engineering ticket is covered by its own tests; keep the network
        # out of this one.
        patch(
            "src.services.permit_dev_alert_service.report_permit_failure",
            AsyncMock(),
        ),
    ):
        yield uploaded


async def _save(**overrides):
    from src.workers.tasks.permit_automation import _save_failure_proof

    kwargs = {
        "carrier_id": 1,
        "vehicle_id": 2,
        "user_id": 3,
        "permit_type": "oregon",
        "portal_name": "Oregon Trucking Online",
        "error": "portal_unavailable",
        "message": "The portal did not respond.",
        "proof_bytes": None,
    }
    kwargs.update(overrides)
    return await _save_failure_proof(**kwargs)


class TestScreenshotRecoveredFromTheCaptureScope:
    async def test_a_branch_that_dropped_the_image_still_attaches_it(self, s3_and_db):
        with capture_permit_run():
            record_screenshot(b"PNGBYTES", page_url="https://or/checkout")
            failure: dict = {"category": "portal_unavailable"}
            result = await _save(failure=failure)

        assert s3_and_db["bytes"] == b"PNGBYTES"
        assert s3_and_db["content_type"] == "image/png"
        assert s3_and_db["key"].endswith(".png")
        assert result["proof_document_id"] == 77
        # Counted as real visual proof, so the operator's modal links it too.
        assert failure["evidence"]["screenshot_url"] == "https://s3/failure.png"

    async def test_an_image_the_caller_carried_wins(self, s3_and_db):
        """The branch that *did* thread its screenshot out knows best."""
        with capture_permit_run():
            record_screenshot(b"STALE-LOGIN-PAGE")
            await _save(proof_bytes=b"THE-BRANCH-S-OWN-SHOT")

        assert s3_and_db["bytes"] == b"THE-BRANCH-S-OWN-SHOT"

    async def test_a_pure_http_failure_still_gets_its_text_fallback(self, s3_and_db):
        """No browser page open means no picture — and that is fine."""
        with capture_permit_run():
            result = await _save()

        assert s3_and_db["content_type"] == "text/plain"
        assert b"portal_unavailable" in s3_and_db["bytes"]
        assert result["proof_document_id"] == 77

    async def test_no_scope_open_behaves_exactly_as_before(self, s3_and_db):
        await _save()

        assert s3_and_db["content_type"] == "text/plain"


class TestCaptureNeverBreaksTheFailurePath:
    async def test_a_capture_lookup_that_explodes_falls_back_to_text(
        self, s3_and_db, monkeypatch
    ):
        """The operator's result outranks the engineering diagnostic, always."""
        from fleetmule_core.integrations.permits import failure_capture

        def _boom():
            raise RuntimeError("contextvar machinery exploded")

        monkeypatch.setattr(failure_capture, "current_run", _boom)

        result = await _save()

        assert result["success"] is False
        assert result["error"] == "portal_unavailable"
        assert s3_and_db["content_type"] == "text/plain"


# Every Celery task in the permit modules, and what it owes a failed run.
#
# `portal=True` means the task drives a real portal session, so it must open a
# capture scope *and* have a route to the Linear funnel. `funnel` names how it
# gets there — several routes exist because the actions were built at
# different times, and the table records that rather than pretending
# otherwise.
#
# Listed exhaustively, and cross-checked below against the modules themselves,
# because the failure mode here is silence: add-vehicle, remove-vehicle,
# list-vehicles and sync-inventory each ran in production reporting nothing at
# all, and nothing failed to tell anyone.
PERMIT_TASKS = [
    # (module, task, portal, funnel-or-reason)
    ("permit_automation", "get_permit_document_browser", True, "report_permit_failure"),
    ("permit_automation", "run_permit_automation", True, "create_permit_failure_task"),
    ("permit_automation", "pay_ctc_past_due_fee", True, "_save_failure_proof"),
    ("permit_sync", "sync_permit_inventory", True, "_failure_reporter"),
    ("permit_sync", "fetch_full_inventory", True, "report_permit_failure"),
    ("permit_sync", "request_hut_vehicle_list", True, "_finalize_failed"),
    ("permit_sync", "list_vehicles_browser", True, "_failure_reporter"),
    ("permit_sync", "add_vehicle_to_portal", True, "_failure_reporter"),
    ("permit_sync", "remove_vehicle_from_portal", True, "_failure_reporter"),
    ("permit_sync", "verify_portal_credentials", True, "report_permit_failure"),
    ("permit_retry", "run_permit_retry", True, "_finalize_permit_result"),
    ("permit_health", "check_portal_health", True, "report_permit_failure"),
    # Dispatchers and DB-only sweeps — no portal session of their own, so
    # nothing to photograph and nothing to file. The work they dispatch is
    # covered by its own row above.
    (
        "permit_health",
        "run_permit_health_checks",
        False,
        "dispatches check_portal_health",
    ),
    ("permit_poll", "poll_permit_sync", False, "dispatches sync_permit_inventory"),
    ("permit_renewal", "scan_and_process_renewals", False, "dispatches permit fetches"),
    ("permit_retry", "process_permit_retries", False, "dispatches run_permit_retry"),
    ("permit_sync", "ingest_hut_vehicle_list", False, "parses an email attachment"),
    ("permit_sync", "sweep_stale_hut_requests", False, "DB-only sweep"),
    ("permit_sync", "sweep_stale_inventory_fetches", False, "DB-only sweep"),
    ("permit_sync", "sweep_stale_permit_runs", False, "DB-only sweep"),
]

PORTAL_TASKS = [
    (f"src.workers.tasks.{module}", task)
    for module, task, portal, _ in PERMIT_TASKS
    if portal
]


class TestTheTableIsComplete:
    def test_every_permit_celery_task_is_accounted_for(self):
        """A new portal action must not be able to ship reporting nothing.

        Scans the permit task modules for `@app.task` and requires each one to
        appear in `PERMIT_TASKS`, which forces whoever adds the next action to
        say whether it touches a portal — and therefore whether it owes a
        ticket.
        """
        import ast
        import pathlib

        declared = {(m, t) for m, t, _, _ in PERMIT_TASKS}
        found = set()
        for path in pathlib.Path("src/workers/tasks").glob("permit_*.py"):
            tree = ast.parse(path.read_text())
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                if any("app.task" in ast.unparse(d) for d in node.decorator_list):
                    found.add((path.stem, node.name))

        assert found == declared, (
            "PERMIT_TASKS is out of date. Missing from the table: "
            f"{sorted(found - declared)}. Listed but no longer a task: "
            f"{sorted(declared - found)}."
        )


class TestTasksOpenTheScope:
    """Every permit task that can file a ticket has to open a capture scope.

    Placement matters as much as presence: the scope must be entered in the
    task's *synchronous* body, so all of its ``run_async`` calls share one
    evidence object. A scope opened inside the first ``run_async`` would be
    closed before the failure is reported from the next one — the exact bug
    that would silently produce empty tickets again.
    """

    @pytest.mark.parametrize(("module", "task"), PORTAL_TASKS)
    def test_the_scope_wraps_every_run_async_call(self, module, task):
        import importlib
        import inspect
        import textwrap

        source = inspect.getsource(getattr(importlib.import_module(module), task).run)
        body = textwrap.dedent(source)

        assert "with capture_permit_run():" in body, (
            f"{task} can file a permit failure ticket but opens no capture "
            "scope, so its screenshot and log will not reach Linear."
        )
        scope_at = body.index("with capture_permit_run():")
        first_run_async = body.index("run_async(")
        assert scope_at < first_run_async, (
            f"{task} opens its capture scope after its first run_async call; "
            "evidence collected there will be lost."
        )


class TestEveryPortalActionHasAFunnel:
    """A portal action that reports nothing is invisible when it breaks."""

    @pytest.mark.parametrize(
        ("module", "task", "funnel"),
        [(m, t, f) for m, t, portal, f in PERMIT_TASKS if portal],
    )
    def test_the_declared_funnel_exists_in_the_module(self, module, task, funnel):
        import importlib
        import inspect

        source = inspect.getsource(
            importlib.import_module(f"src.workers.tasks.{module}")
        )
        assert funnel in source, (
            f"{task} is declared to report failures via `{funnel}`, but that "
            f"symbol is not in {module}.py any more — the route is broken."
        )
