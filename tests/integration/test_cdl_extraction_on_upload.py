"""A CDL filed without ``use_ai`` is read in the background straight away.

ENG-952: the paid MVR/PSP order check compares the licence number with the
number read off the CDL on file and never reads one itself, so a CDL left to
the daily backfill — which takes the oldest 50 unread documents per carrier —
was still unread a day later when the wrong-number order went out.
"""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.workers.tasks import cdl_extraction
from tests.conftest import give_carrier_access


async def _carrier_and_candidate(
    db: AsyncSession, owner: User, *, usdot: str
) -> tuple[Client, Driver]:
    carrier = Client(
        name="CDL Read Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await give_carrier_access(db, owner, carrier)
    candidate = Driver(
        client_id=carrier.id,
        first_name="Kevin",
        last_name="Erhart",
        status=DriverStatus.lead,
    )
    await candidate.save(db)
    return carrier, candidate


async def _upload(client, token, carrier, candidate, *, document_type, use_ai):
    with patch(
        "src.api.v1.endpoints.documents.get_s3_service",
        return_value=MagicMock(upload_file=MagicMock(return_value=True)),
    ):
        return await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/upload",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("cdl.jpg", b"fakejpeg", "image/jpeg")},
            data={
                "entity_type": "driver",
                "entity_id": str(candidate.id),
                "document_type": document_type,
                "use_ai": "true" if use_ai else "false",
            },
        )


class TestUploadQueuesCdlRead:
    # The second spelling is the slot under another casing and spacing.
    @pytest.mark.usefixtures("broker_dispatch_inline")
    @pytest.mark.parametrize("document_type", ["CDL Front", "cdl  back"])
    @pytest.mark.asyncio
    async def test_cdl_without_use_ai_is_queued(
        self, client: AsyncClient, db, admin_user, admin_token, document_type
    ):
        carrier, candidate = await _carrier_and_candidate(
            db,
            admin_user,
            usdot="9520001" if document_type == "CDL Front" else "9520002",
        )
        with patch.object(cdl_extraction.extract_cdl_document, "delay") as delay:
            resp = await _upload(
                client,
                admin_token,
                carrier,
                candidate,
                document_type=document_type,
                use_ai=False,
            )

        assert resp.status_code == 201, resp.text
        delay.assert_called_once_with(resp.json()["id"], carrier.id)

    @pytest.mark.asyncio
    async def test_other_documents_are_not_queued(
        self, client: AsyncClient, db, admin_user, admin_token
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520101"
        )
        with patch.object(cdl_extraction.extract_cdl_document, "delay") as delay:
            resp = await _upload(
                client,
                admin_token,
                carrier,
                candidate,
                document_type="Medical card",
                use_ai=False,
            )

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @pytest.mark.asyncio
    async def test_cdl_read_inline_with_use_ai_is_not_queued_again(
        self, client: AsyncClient, db, admin_user, admin_token
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520102"
        )
        with (
            patch.object(cdl_extraction.extract_cdl_document, "delay") as delay,
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(return_value={}),
            ) as inline,
        ):
            resp = await _upload(
                client,
                admin_token,
                carrier,
                candidate,
                document_type="CDL Front",
                use_ai=True,
            )

        assert resp.status_code == 201, resp.text
        inline.assert_awaited_once()
        delay.assert_not_called()


class TestExtractCdlTask:
    @pytest.fixture(autouse=True)
    def _task_session(self, db, monkeypatch):
        @asynccontextmanager
        async def _fake_db():
            yield db

        monkeypatch.setattr(cdl_extraction, "get_async_db", _fake_db)

    @pytest.fixture()
    def process(self, monkeypatch):
        fake = AsyncMock(return_value={"status": "success"})
        monkeypatch.setattr(
            "src.workers.tasks.automation_runner._process_backfill_document", fake
        )
        return fake

    @pytest.fixture(autouse=True)
    def rescan(self, monkeypatch):
        from src.workers.tasks import driver_post_save

        fake = MagicMock()
        monkeypatch.setattr(driver_post_save.run_compliance_scan, "delay", fake)
        return fake

    @pytest.fixture()
    def credit(self, monkeypatch):
        fake = AsyncMock(return_value=(True, 0, 100))
        monkeypatch.setattr(
            "fleetmule_core.services.usage.usage_service.check_credit_limit", fake
        )
        return fake

    async def _doc(self, db, carrier, candidate, *, extracted=None):
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=candidate.id,
            document_type="CDL Front",
            extracted_data=extracted,
        )
        await doc.save(db)
        return doc

    @pytest.mark.asyncio
    async def test_unread_cdl_is_read_and_attributed(
        self, db, admin_user, process, credit, rescan
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520201"
        )
        doc = await self._doc(db, carrier, candidate)

        result = await cdl_extraction._extract(doc.id, carrier.id)

        assert result == {"status": "success"}
        process.assert_awaited_once_with(db, doc.id, carrier.id, trigger="cdl_upload")
        # The read dated the CDL after the upload's own rescan ran.
        rescan.assert_called_once_with(carrier.id)

    @pytest.mark.asyncio
    async def test_a_failed_read_queues_no_rescan(
        self, db, admin_user, process, credit, rescan
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520205"
        )
        doc = await self._doc(db, carrier, candidate)
        process.return_value = {"status": "failed", "error": "model unavailable"}

        result = await cdl_extraction._extract(doc.id, carrier.id)

        assert result == {"status": "failed"}
        rescan.assert_not_called()

    @pytest.mark.asyncio
    async def test_already_read_cdl_is_left_alone(
        self, db, admin_user, process, credit
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520202"
        )
        doc = await self._doc(
            db, carrier, candidate, extracted={"license_number": "C2515706"}
        )

        result = await cdl_extraction._extract(doc.id, carrier.id)

        assert result == {"status": "already_extracted"}
        process.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_another_carriers_id_reads_nothing(
        self, db, admin_user, process, credit
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520203"
        )
        doc = await self._doc(db, carrier, candidate)

        result = await cdl_extraction._extract(doc.id, carrier.id + 1000)

        assert result == {"status": "missing"}
        process.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_exhausted_credit_reads_nothing(
        self, db, admin_user, process, credit
    ):
        carrier, candidate = await _carrier_and_candidate(
            db, admin_user, usdot="9520204"
        )
        doc = await self._doc(db, carrier, candidate)
        credit.return_value = (False, 100, 100)

        result = await cdl_extraction._extract(doc.id, carrier.id)

        assert result == {"status": "credit_exhausted"}
        process.assert_not_awaited()


def _core_queues_cdl_reads() -> bool:
    from fleetmule_core.workers import dispatch

    return hasattr(dispatch, "enqueue_cdl_read")


@pytest.mark.skipif(
    not _core_queues_cdl_reads(),
    reason="the pinned fleetmule-core predates enqueue_cdl_read",
)
class TestCoreQueuesThisTask:
    """fleetmule-core queues this task by name for callers outside this app
    (the agents layer's upload_document); the name, the keyword arguments
    and the queue it sends are a contract with the task registered here."""

    def test_the_name_is_this_tasks(self) -> None:
        from fleetmule_core.workers.dispatch import CDL_READ_TASK_NAME

        from src.workers.celery_app import app

        assert CDL_READ_TASK_NAME == cdl_extraction.extract_cdl_document.name
        assert CDL_READ_TASK_NAME in app.tasks

    def test_the_keyword_arguments_are_its_parameters(self) -> None:
        from fleetmule_core.workers import dispatch

        with patch.object(dispatch, "send_task") as send:
            dispatch.enqueue_cdl_read(document_id=1, client_id=2)

        sent = set(send.call_args.kwargs["kwargs"])
        params = set(
            inspect.signature(cdl_extraction.extract_cdl_document.run).parameters
        )
        assert sent == params

    def test_the_queue_is_one_a_worker_consumes(self) -> None:
        from fleetmule_core.workers.dispatch import CDL_READ_QUEUE

        from src.workers.celery_app import app

        assert CDL_READ_QUEUE == app.conf.task_default_queue
