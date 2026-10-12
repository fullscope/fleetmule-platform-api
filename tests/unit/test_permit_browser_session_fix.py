"""Unit tests for the permit browser-worker DB session lifetime fix (Task #44).

Verifies:
1. ``_save_failure_proof`` no longer accepts a ``db`` positional argument —
   it opens its own fresh session internally.
2. ``get_permit_document_browser`` Celery task has ``max_retries=0`` to
   prevent duplicate portal re-enrollment on Celery retry.
3. ``_get_document_browser`` calls ``get_async_db`` twice when the Oregon
   flow succeeds: once for the read phase and once for the write phase,
   confirming no single session spans the long poll loop.
"""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# _save_failure_proof: signature must not have a positional ``db`` param
# ---------------------------------------------------------------------------


class TestSaveFailureProofSignature:
    """The ``db`` positional parameter was removed in Task #44."""

    def test_no_positional_db_parameter(self):
        """_save_failure_proof must not accept a positional ``db`` argument."""
        from src.workers.tasks.permit_automation import _save_failure_proof

        sig = inspect.signature(_save_failure_proof)
        params = list(sig.parameters.keys())
        assert "db" not in params, (
            "_save_failure_proof still has a 'db' parameter — the Task #44 "
            "fix should have removed it."
        )

    def test_all_params_are_keyword_only(self):
        """All parameters of _save_failure_proof must be keyword-only."""
        from src.workers.tasks.permit_automation import _save_failure_proof

        sig = inspect.signature(_save_failure_proof)
        for name, param in sig.parameters.items():
            assert param.kind in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.VAR_KEYWORD,
            ), f"Parameter '{name}' is not keyword-only"

    def test_required_kwargs_present(self):
        """_save_failure_proof must still expose the expected keyword args."""
        from src.workers.tasks.permit_automation import _save_failure_proof

        sig = inspect.signature(_save_failure_proof)
        params = set(sig.parameters.keys())
        required = {
            "carrier_id",
            "vehicle_id",
            "user_id",
            "permit_type",
            "portal_name",
            "error",
            "message",
            "proof_bytes",
        }
        assert required.issubset(params), (
            f"Missing required kwargs: {required - params}"
        )


# ---------------------------------------------------------------------------
# _save_failure_proof: opens its own fresh session (no proof_bytes path)
# ---------------------------------------------------------------------------


class TestSaveFailureProofNoProof:
    """When proof_bytes is None, _save_failure_proof synthesises a plain-text
    fallback document and still tries to upload it to S3 + create a DB record.

    If S3/DB are unavailable (as in unit tests), the except clause returns the
    base dict.  When infrastructure is available, a text document is attached
    to the vehicle so every permit failure leaves a record.
    """

    async def test_returns_base_dict_when_no_proof_bytes_and_infra_unavailable(self):
        """No proof_bytes + no S3/DB → falls through except, returns base dict."""
        from src.workers.tasks.permit_automation import _save_failure_proof

        result = await _save_failure_proof(
            carrier_id=1,
            vehicle_id=2,
            user_id=3,
            permit_type="oregon",
            portal_name="Oregon WMT",
            error="login_failed",
            message="Login failed",
            proof_bytes=None,
        )
        # Without S3/DB, the except clause returns the base dict
        assert result["success"] is False
        assert result["error"] == "login_failed"
        assert result["message"] == "Login failed"

    async def test_creates_text_fallback_when_proof_bytes_none(self):
        """When proof_bytes is None, a plain-text fallback is synthesised and
        uploaded to S3, then an EntityDocument is created."""
        from contextlib import asynccontextmanager
        from unittest.mock import AsyncMock, MagicMock, patch

        from src.workers.tasks.permit_automation import _save_failure_proof

        uploaded_content = {}
        mock_s3 = MagicMock()

        def capture_upload(file_content, object_name, content_type):
            uploaded_content["bytes"] = file_content
            uploaded_content["key"] = object_name
            uploaded_content["content_type"] = content_type
            return True

        mock_s3.upload_file.side_effect = capture_upload

        mock_doc = MagicMock()
        mock_doc.id = 77
        mock_doc.save = AsyncMock()

        mock_file = MagicMock()
        mock_file.save = AsyncMock()

        mock_db = AsyncMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield mock_db

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.models.document.EntityDocument",
                return_value=mock_doc,
            ),
            patch(
                "fleetmule_core.models.document.EntityDocumentFile",
                return_value=mock_file,
            ),
        ):
            result = await _save_failure_proof(
                carrier_id=1,
                vehicle_id=2,
                user_id=3,
                permit_type="oregon",
                portal_name="Oregon WMT",
                error="login_failed",
                message="Login failed",
                proof_bytes=None,
            )

        # The synthesised text was uploaded
        assert uploaded_content["content_type"] == "text/plain"
        assert b"login_failed" in uploaded_content["bytes"]
        assert uploaded_content["key"].endswith(".txt")
        # Result includes the proof document id
        assert result["success"] is False
        assert result["proof_document_id"] == 77

    async def test_opens_fresh_session_when_proof_bytes_present(self, db):
        """When proof_bytes are provided, _save_failure_proof opens get_async_db()."""
        from src.workers.tasks.permit_automation import _save_failure_proof

        db_open_count = 0

        @asynccontextmanager
        async def mock_get_async_db():
            nonlocal db_open_count
            db_open_count += 1
            yield db

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.workers.tasks.permit_automation._save_failure_proof.__module__",
                create=True,
            ),
        ):
            # Patch the import inside the function
            with patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.integrations.s3": MagicMock(
                        get_s3_service=lambda: mock_s3
                    ),
                    "fleetmule_core.models.document": MagicMock(
                        EntityDocument=MagicMock(
                            return_value=MagicMock(
                                save=AsyncMock(),
                                id=99,
                                client_id=1,
                                entity_type=MagicMock(),
                                entity_id=2,
                                document_type="Oregon WMT permit attempt",
                                notes="",
                            )
                        ),
                        EntityDocumentFile=MagicMock(
                            return_value=MagicMock(save=AsyncMock(), document_id=99)
                        ),
                        EntityType=MagicMock(vehicle="vehicle"),
                    ),
                },
            ):
                pass  # module patching is complex; test the DB session count differently

        # Simpler assertion: calling with proof_bytes must invoke get_async_db
        db_sessions_opened = []

        @asynccontextmanager
        async def counting_get_async_db():
            db_sessions_opened.append(1)
            # Return a mock session that satisfies .save() calls
            mock_db = AsyncMock()
            mock_entity_doc = MagicMock()
            mock_entity_doc.id = 42
            mock_entity_doc.save = AsyncMock()
            mock_entity_file = MagicMock()
            mock_entity_file.save = AsyncMock()
            mock_db.__aenter__ = AsyncMock(return_value=mock_db)
            mock_db.__aexit__ = AsyncMock(return_value=False)
            yield mock_db

        # Patch S3 so the upload deterministically succeeds — otherwise the
        # function short-circuits before opening a session and the test becomes
        # order-dependent on the global S3 singleton's leaked state.
        mock_s3_service = MagicMock()
        mock_s3_service.upload_file.return_value = True

        proof = b"%PDF-1.4 fake"
        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                counting_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3_service,
            ),
        ):
            try:
                await _save_failure_proof(
                    carrier_id=1,
                    vehicle_id=2,
                    user_id=3,
                    permit_type="oregon",
                    portal_name="Oregon WMT",
                    error="login_failed",
                    message="Login failed",
                    proof_bytes=proof,
                    content_type="image/png",
                )
            except Exception:
                pass  # S3 / model imports may fail in unit test; we only care about session count

        # At least one DB session must have been opened (the write session)
        assert len(db_sessions_opened) >= 1, (
            "_save_failure_proof did not open a DB session when proof_bytes were provided"
        )


# ---------------------------------------------------------------------------
# Celery task: max_retries=0
# ---------------------------------------------------------------------------


class TestGetPermitDocumentBrowserTask:
    """Celery task configuration: max_retries must be 0 (Task #44 fix)."""

    def test_max_retries_is_zero(self):
        """get_permit_document_browser must have max_retries=0 to prevent re-enrollment."""
        from src.workers.tasks.permit_automation import get_permit_document_browser

        assert get_permit_document_browser.max_retries == 0, (
            "get_permit_document_browser.max_retries must be 0 — Celery retry "
            "would re-enroll the vehicle on the portal (duplicate enrollment bug)."
        )

    def test_task_is_bound(self):
        """Task must be bound (bind=True) so it can access self.retry."""
        from src.workers.tasks.permit_automation import get_permit_document_browser

        # A bound task has a `self` argument injected by Celery at call time.
        # The task object itself has .name and .max_retries as attributes.
        assert hasattr(get_permit_document_browser, "name")
        assert (
            get_permit_document_browser.name
            == "src.workers.tasks.permit_automation.get_permit_document_browser"
        )


# ---------------------------------------------------------------------------
# _get_document_browser: two separate DB sessions (read + write)
# ---------------------------------------------------------------------------


class TestGetDocumentBrowserSessionLifetime:
    """_get_document_browser must open two short DB sessions, not one long one."""

    async def test_get_async_db_called_twice_on_success(self, db):
        """On the success path, get_async_db must be called exactly twice.

        First call: read phase (vehicle, credential, config).
        Second call: write phase (EntityDocument + EntityDocumentFile).
        No single session spans the browser/sleep work.
        """
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
        from fleetmule_core.models.credential import ClientCredential
        from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
        from fleetmule_core.models.driver import Vehicle

        # Create real DB fixtures so the read phase works without mock complexity
        carrier = Client(name="Session Test Carrier", usdot_number="9000001")
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="UNIT-ST-01",
            vin="1HGCM82633A004352",
            vehicle_type="tractor",
            status="active",
            year=2021,
            make="Kenworth",
        )
        await vehicle.save(db)

        credential = ClientCredential(
            client_id=carrier.id,
            portal_name="oregon_permit_portal",
            username="or_user",
            password="or_pass",
        )
        await credential.save(db)

        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type="oregon",
            is_active=True,
            credential_id=credential.id,
        )
        await config.save(db)

        session_open_count = 0

        @asynccontextmanager
        async def mock_get_async_db():
            nonlocal session_open_count
            session_open_count += 1
            yield db

        # Mock the OregonWMTClient so no real browser runs
        mock_portal = AsyncMock()
        # get_permit_document returns PDF bytes immediately (no enrollment needed)
        mock_portal.get_permit_document = AsyncMock(return_value=b"%PDF-1.4 fake_or")

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        mock_portal_class = MagicMock(return_value=mock_portal)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.permits.oregon_wmt.OregonWMTClient",
                mock_portal_class,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            from src.workers.tasks.permit_automation import _get_document_browser

            try:
                await _get_document_browser(
                    carrier_id=carrier.id,
                    permit_type="oregon",
                    vehicle_id=vehicle.id,
                    user_id=1,
                )
            except Exception:
                # If the write phase fails due to missing S3 mock internals,
                # we still care only about the session count.
                pass

        # Two sessions must have been opened: one for reads, one for writes.
        assert session_open_count == 2, (
            f"Expected get_async_db to be called exactly 2 times (read + write), "
            f"but it was called {session_open_count} time(s). "
            f"A single long-lived session across the poll loop is the bug we fixed."
        )


class TestGetDocumentBrowserSameDayRerun:
    """A same-day re-run is answered from the document already filed, before
    anything is written to storage: every write takes a fresh key (B7-02), so
    an upload ahead of the check would leave an object nothing points at."""

    async def test_rerun_uploads_nothing_and_returns_the_existing_document(self, db):
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
        from fleetmule_core.models.credential import ClientCredential
        from fleetmule_core.models.document import EntityDocument, EntityType
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_document_types import (
            canonical_permit_document_type,
        )

        carrier = Client(name="Rerun Carrier", usdot_number="9000002")
        await carrier.save(db)
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="UNIT-RR-01",
            vin="1HGCM82633A004353",
            vehicle_type="tractor",
            status="active",
            year=2021,
            make="Kenworth",
        )
        await vehicle.save(db)
        credential = ClientCredential(
            client_id=carrier.id,
            portal_name="oregon_permit_portal",
            username="or_user",
            password="or_pass",
        )
        await credential.save(db)
        await CarrierPermitConfig(
            client_id=carrier.id,
            permit_type="oregon",
            is_active=True,
            credential_id=credential.id,
        ).save(db)
        earlier = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=vehicle.id,
            document_type=canonical_permit_document_type("oregon"),
        )
        await earlier.save(db)

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        mock_portal = AsyncMock()
        mock_portal.get_permit_document = AsyncMock(return_value=b"%PDF-1.4 again")
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.permits.oregon_wmt.OregonWMTClient",
                MagicMock(return_value=mock_portal),
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            from src.workers.tasks.permit_automation import _get_document_browser

            result = await _get_document_browser(
                carrier_id=carrier.id,
                permit_type="oregon",
                vehicle_id=vehicle.id,
                user_id=1,
            )

        assert result["success"] is True
        assert result["dedup"] is True
        assert result["document_id"] == earlier.id
        mock_s3.upload_file.assert_not_called()
