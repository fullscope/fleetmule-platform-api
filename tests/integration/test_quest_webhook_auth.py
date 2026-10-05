"""The Quest webhook answers only on its configured secret path (ENG-993).

Quest signs nothing, and a result is matched to a candidate by
``ClientReferenceID = "{client_id}:{driver_id}"`` — two guessable integers —
so before this anyone could post a passed drug test for any pending candidate.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient

from src.api.v1.endpoints import webhooks

_RESULT = (
    "<OrderResult><ClientReferenceID>71:1234</ClientReferenceID>"
    "<OrderResultID>NEGATIVE</OrderResultID></OrderResult>"
)
_SECRET_PATH = "/api/v1/webhooks/quest/s3cr3t-T0ken_value"


def _settings(webhook_path: str, env: str) -> MagicMock:
    settings = MagicMock()
    settings.quest_esp.webhook_path = webhook_path
    settings.ENV = env
    settings.WEBHOOK_RATE_LIMIT = "1000/minute"
    return settings


@pytest.fixture
def processed():
    event = MagicMock(id=9, driver_id=1234, error="boom: internal detail")
    with (
        patch(
            "fleetmule_core.services.quest_webhook_service.process_quest_order_result",
            AsyncMock(return_value=event),
        ) as result,
        patch(
            "fleetmule_core.integrations.quest_esp.xml_parse.parse_inbound_order_result",
            return_value={},
        ),
    ):
        yield result


async def _post(client: AsyncClient, path: str, webhook_path: str, env: str):
    with patch.object(
        webhooks, "get_settings", return_value=_settings(webhook_path, env)
    ):
        return await client.post(
            path, content=_RESULT, headers={"Content-Type": "application/xml"}
        )


@pytest.mark.parametrize(
    "path",
    ["/api/v1/webhooks/quest", "/api/v1/webhooks/quest/guess", _SECRET_PATH + "x"],
)
async def test_anything_but_the_configured_path_is_not_found(
    client: AsyncClient, processed, path: str
):
    resp = await _post(client, path, _SECRET_PATH, "prod")

    assert resp.status_code == 404, resp.text
    processed.assert_not_awaited()


async def test_the_configured_path_is_processed_and_says_nothing_back(
    client: AsyncClient, processed
):
    resp = await _post(client, _SECRET_PATH, _SECRET_PATH, "prod")

    assert resp.status_code == 200, resp.text
    processed.assert_awaited_once()
    assert resp.json() == {"message_type": "OrderResult", "received": True}


@pytest.mark.parametrize("env", ["prod", "staging"])
async def test_a_bare_default_path_is_refused_in_strict_envs(
    client: AsyncClient, processed, env: str
):
    resp = await _post(client, "/api/v1/webhooks/quest", "/api/v1/webhooks/quest", env)

    assert resp.status_code == 503, resp.text
    processed.assert_not_awaited()


async def test_a_bare_default_path_still_works_in_dev(client: AsyncClient, processed):
    resp = await _post(
        client, "/api/v1/webhooks/quest", "/api/v1/webhooks/quest", "dev"
    )

    assert resp.status_code == 200, resp.text
    processed.assert_awaited_once()
