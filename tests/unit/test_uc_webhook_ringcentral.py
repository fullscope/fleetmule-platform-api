"""The RingCentral webhook hands a text it failed to ingest to a retrying task."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import Response

from src.api.v1.endpoints import uc_webhook_ringcentral as webhook

_PAYLOAD = {
    "uuid": "evt-1",
    "event": "/restapi/v1.0/account/~/extension/~/message-store/instant?type=SMS",
    "body": {"id": "11", "subject": "hi"},
}


def _request(payload: dict) -> MagicMock:
    request = MagicMock()
    request.headers = {}
    # The route reads the raw body and parses it itself.
    request.body = AsyncMock(return_value=json.dumps(payload).encode())
    return request


async def _post(process: AsyncMock) -> tuple[dict, MagicMock]:
    inbox = SimpleNamespace(id=7)
    send_task = MagicMock()
    with (
        patch.object(webhook.UcInbox, "find", AsyncMock(return_value=inbox)),
        patch.object(webhook, "get_ringcentral_credentials", return_value={}),
        patch.object(webhook.RingCentralSmsIncomingService, "process", process),
        patch("src.workers.celery_app.app.send_task", send_task),
    ):
        result = await webhook.receive_ringcentral_event(
            inbox_id=7,
            request=_request(_PAYLOAD),
            response=Response(),
            db=AsyncMock(),
            dispatcher=AsyncMock(),
        )
    return result, send_task


class TestInlineSmsFailure:
    async def test_a_text_that_fails_inline_is_queued_for_a_retry(self):
        # RingCentral never redelivers, so answering 500 would lose the text.
        result, send_task = await _post(AsyncMock(side_effect=RuntimeError("boom")))

        assert result == {"ok": True}
        send_task.assert_called_once_with(
            "src.workers.tasks.uc_ingest_recovery.retry_ringcentral_sms",
            args=[7, _PAYLOAD],
        )

    async def test_a_text_ingested_inline_is_not_queued(self):
        result, send_task = await _post(AsyncMock(return_value=None))

        assert result == {"ok": True}
        send_task.assert_not_called()


class TestRetryTask:
    def test_the_retry_task_retries_on_failure(self):
        from src.workers.tasks.uc_ingest_recovery import retry_ringcentral_sms

        assert Exception in retry_ringcentral_sms.autoretry_for
        assert retry_ringcentral_sms.max_retries == 3

    async def test_the_retry_task_ingests_through_the_inbound_service(self):
        from src.workers.tasks import uc_ingest_recovery as recovery

        inbox = SimpleNamespace(id=7)
        process = AsyncMock()
        db, dispatcher = AsyncMock(), AsyncMock()

        class _Ctx:
            async def __aenter__(self):
                return db, dispatcher

            async def __aexit__(self, *exc):
                return False

        with (
            patch.object(recovery, "_dispatching", lambda: _Ctx()),
            patch(
                "fleetmule_core.models.uc_inbox.UcInbox.find",
                AsyncMock(return_value=inbox),
            ),
            patch(
                "src.services.unifiedchat_service.ringcentral_sms.incoming."
                "RingCentralSmsIncomingService.process",
                process,
            ),
        ):
            await recovery._retry_ringcentral_sms(7, _PAYLOAD)

        process.assert_awaited_once_with(_PAYLOAD)
