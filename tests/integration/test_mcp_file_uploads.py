"""External MCP clients filing documents through the real MCP server (ENG-962).

The reported path: a Claude.ai connector called ``upload_document`` and got a
422, because the MCP proxy sends JSON and the route reads a multipart form.
These run the real ``_mcp_server`` against the real app — auth through the MCP
token, the carrier permission gate, the route's own validation — with only S3,
Redis and Celery stood in.
"""

from __future__ import annotations

import base64
import json
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
from fastmcp import Client as MCPClient
from fastmcp.exceptions import ToolError
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.document import EntityDocument
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from sqlmodel import select

from src.main import _mcp_server, app
from src.mcp import file_bridge
from tests.conftest import give_carrier_access
from tests.fakes import FailingRedis, FakeRedis, FakeS3, signed_in_to_mcp

pytestmark = pytest.mark.asyncio

_UPLOADS = "/api/v1/public/uploads"


@pytest.fixture
def redis() -> FakeRedis:
    fake = FakeRedis()
    with patch.object(file_bridge, "make_redis", return_value=fake):
        yield fake


@pytest.fixture
def s3() -> FakeS3:
    fake = FakeS3()
    with (
        patch(
            "fleetmule_core.integrations.s3.s3_service.get_s3_service",
            return_value=fake,
        ),
        patch("src.api.v1.endpoints.public_uploads.get_s3_service", return_value=fake),
        patch("src.api.v1.endpoints.documents.get_s3_service", return_value=fake),
        patch("src.workers.tasks.driver_post_save.run_compliance_scan"),
    ):
        yield fake


async def _driver(db, admin_user: User) -> tuple[Carrier, Driver]:
    carrier = Carrier(name="MCP Upload Carrier", usdot_number="9620001")
    await carrier.save(db)
    await give_carrier_access(db, admin_user, carrier)
    driver = Driver(
        client_id=carrier.id,
        first_name="Dana",
        last_name="Mcp",
        status=DriverStatus.active,
    )
    await driver.save(db)
    return carrier, driver


async def _documents(db, driver: Driver) -> list[EntityDocument]:
    result = await db.exec(
        select(EntityDocument).where(EntityDocument.entity_id == driver.id)
    )
    return list(result.all())


async def _link(redis: FakeRedis) -> str:
    link = await file_bridge.create_upload(
        redis, principal="p", filename="a.pdf", content_type=None, base_url=""
    )
    return link["upload_id"]


def _staged(s3: FakeS3) -> list[bytes]:
    return [
        v for k, v in s3.objects.items() if k.startswith(file_bridge.STAGING_PREFIX)
    ]


class TestSurface:
    async def test_every_upload_tool_takes_a_file_ref_and_the_presign_flow_is_gone(
        self,
    ):
        async with MCPClient(_mcp_server) as mcp:
            tools = {t.name: t for t in await mcp.list_tools()}

        assert "create_upload_link" in tools
        # Hidden, not misnamed: each is a live operation of the app.
        operation_ids = {
            op.get("operationId")
            for path in app.openapi()["paths"].values()
            for op in path.values()
        }
        presign_flow = {
            "generate_presigned_url",
            "presign_incident_attachment_upload",
            "presign_task_attachment",
            "record_task_attachment",
        }
        assert presign_flow <= operation_ids
        assert not presign_flow & set(tools)

        with_files = {
            name
            for name, tool in tools.items()
            if "upload_id" in json.dumps(tool.inputSchema)
            and name != "create_upload_link"
        }
        # The tools that were dead for external clients; naming some keeps this
        # from passing over an empty surface.
        assert {"upload_document", "bulk_document_intake", "scan_cdl"} <= with_files
        leftover = [
            name
            for name, tool in tools.items()
            if "application/octet-stream" in json.dumps(tool.inputSchema)
        ]
        assert leftover == []

    async def test_no_upload_tool_description_names_the_storage_provider(self):
        async with MCPClient(_mcp_server) as mcp:
            tools = await mcp.list_tools()

        naming = [
            t.name
            for t in tools
            if "upload_id" in json.dumps(t.inputSchema)
            and "s3" in (t.description or "").lower()
        ]
        assert naming == []


class TestUploadDocumentOverMcp:
    async def test_staged_upload_files_the_document(
        self, client, db, admin_user, redis, s3
    ):
        carrier, driver = await _driver(db, admin_user)

        with signed_in_to_mcp({"email": admin_user.email}):
            async with MCPClient(_mcp_server) as mcp:
                link = (
                    await mcp.call_tool(
                        "create_upload_link", {"filename": "medical.pdf"}
                    )
                ).structured_content

                # MCP_BASE_URL is unset here, so the link is origin-relative.
                put = await client.put(
                    urlsplit(link["upload_url"]).path, content=b"%PDF-1.4 medical"
                )
                assert put.status_code == 200, put.text

                result = await mcp.call_tool(
                    "upload_document",
                    {
                        "client_id": carrier.id,
                        "file": {"upload_id": link["upload_id"]},
                        "entity_type": "driver",
                        "entity_id": driver.id,
                        "document_type": "Medical Card",
                    },
                )

        assert result.structured_content["document_type"] == "Medical Card"
        docs = await _documents(db, driver)
        assert [d.document_type for d in docs] == ["Medical Card"]
        assert [v for k, v in s3.objects.items() if "medical" in k] == [
            b"%PDF-1.4 medical"
        ]
        # The staged copy is released once the document is filed.
        assert _staged(s3) == []

    async def test_inline_file_files_the_document(
        self, client, db, admin_user, redis, s3
    ):
        carrier, driver = await _driver(db, admin_user)

        with signed_in_to_mcp({"email": admin_user.email}):
            async with MCPClient(_mcp_server) as mcp:
                await mcp.call_tool(
                    "upload_document",
                    {
                        "client_id": carrier.id,
                        "file": {
                            "content_base64": base64.b64encode(b"%PDF small").decode(),
                            "filename": "small.pdf",
                        },
                        "entity_type": "driver",
                        "entity_id": driver.id,
                        "document_type": "MVR",
                    },
                )

        assert [d.document_type for d in await _documents(db, driver)] == ["MVR"]

    async def test_carrier_permission_still_applies(
        self, client, db, admin_user, test_user, redis, s3
    ):
        carrier, driver = await _driver(db, admin_user)

        with signed_in_to_mcp({"email": test_user.email}):
            async with MCPClient(_mcp_server) as mcp:
                with pytest.raises(ToolError, match="403"):
                    await mcp.call_tool(
                        "upload_document",
                        {
                            "client_id": carrier.id,
                            "file": {
                                "content_base64": base64.b64encode(b"x").decode(),
                                "filename": "x.pdf",
                            },
                            "entity_type": "driver",
                            "entity_id": driver.id,
                        },
                    )

        assert await _documents(db, driver) == []


class TestPublicUploadRoute:
    async def test_raw_put_is_stored(self, client, redis, s3):
        token = await _link(redis)

        response = await client.put(f"{_UPLOADS}/{token}", content=b"%PDF raw")

        assert response.status_code == 200, response.text
        assert response.json()["size"] == 8
        assert _staged(s3) == [b"%PDF raw"]

    @pytest.mark.parametrize("method", ["put", "post"])
    async def test_a_multipart_body_is_unwrapped_to_its_file(
        self, client, redis, s3, method
    ):
        # What `curl -F file=@unit.pdf` sends. Stored raw, the envelope would
        # become the document.
        token = await _link(redis)

        response = await getattr(client, method)(
            f"{_UPLOADS}/{token}",
            files={"file": ("unit.pdf", b"%PDF inner", "application/pdf")},
        )

        assert response.status_code == 200, response.text
        assert _staged(s3) == [b"%PDF inner"]

    async def test_a_multipart_body_with_two_files_is_refused(self, client, redis, s3):
        token = await _link(redis)

        response = await client.put(
            f"{_UPLOADS}/{token}",
            files=[("a", ("a.pdf", b"1", "x/y")), ("b", ("b.pdf", b"2", "x/y"))],
        )

        assert response.status_code == 422
        assert "exactly one file" in response.text
        assert s3.objects == {}

    async def test_a_link_already_holding_a_file_says_so(self, client, redis, s3):
        token = await _link(redis)
        await client.put(f"{_UPLOADS}/{token}", content=b"first")

        response = await client.put(f"{_UPLOADS}/{token}", content=b"second")

        assert response.status_code == 409
        assert response.json()["detail"] == file_bridge.ALREADY_UPLOADED
        assert _staged(s3) == [b"first"]

    async def test_unknown_token_is_404(self, client, redis, s3):
        response = await client.put(f"{_UPLOADS}/nope", content=b"x")

        assert response.status_code == 404
        assert response.json()["detail"] == file_bridge.UNKNOWN_LINK

    async def test_unknown_token_is_refused_before_the_body_is_read(
        self, client, redis, s3
    ):
        from src.api.v1.endpoints import public_uploads

        async def never(*args, **kwargs):
            raise AssertionError("buffered a body for a token that does not resolve")

        with patch.object(public_uploads, "_read_capped", never):
            response = await client.put(f"{_UPLOADS}/nope", content=b"x")

        assert response.status_code == 404

    @pytest.mark.parametrize("multipart", [False, True])
    async def test_a_file_over_the_cap_is_413_and_stores_nothing(
        self, client, redis, s3, multipart
    ):
        token = await _link(redis)
        body = (
            {"files": {"file": ("a.pdf", b"12345", "application/pdf")}}
            if multipart
            else {"content": b"12345"}
        )

        with patch.object(file_bridge, "UPLOAD_MAX_BYTES", 4):
            response = await client.put(f"{_UPLOADS}/{token}", **body)

        assert response.status_code == 413
        assert s3.objects == {}

    @pytest.mark.parametrize(
        "make_redis",
        [
            lambda: FailingRedis(),
            lambda: (_ for _ in ()).throw(file_bridge.StagingUnavailable("no url")),
        ],
        ids=["redis-down", "redis-not-configured"],
    )
    async def test_store_outage_is_503_and_names_no_host(self, client, s3, make_redis):
        with patch.object(file_bridge, "make_redis", side_effect=make_redis):
            response = await client.put(f"{_UPLOADS}/t", content=b"x")

        assert response.status_code == 503
        assert "redis" not in response.text.lower()

    async def test_route_is_off_the_schema_and_the_token_is_redacted(self):
        from src.middleware.logging_middleware import redact_path

        assert not any("public/uploads" in p for p in app.openapi()["paths"])
        assert redact_path(f"{_UPLOADS}/s3cr3t") == f"{_UPLOADS}/<redacted>"
