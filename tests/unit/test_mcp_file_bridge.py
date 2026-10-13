"""The MCP file bridge: file arguments a JSON-only MCP client can fill (ENG-962).

The end-to-end half drives a real ``FastMCP.from_fastapi`` server over a small
FastAPI app with the same three shapes of ``UploadFile`` the real routes use —
bare, optional and ``list[UploadFile]`` — so what is asserted is what the
route actually parsed, not what the hook meant to send.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel

from src.mcp import file_bridge
from tests.fakes import FailingRedis, FakeRedis, FakeS3, signed_in_to_mcp

PRINCIPAL = "oauth:owner@example.com"
OWNER = {"email": "owner@example.com"}


@pytest.fixture
def redis() -> FakeRedis:
    fake = FakeRedis()
    with patch.object(file_bridge, "make_redis", return_value=fake):
        yield fake


@pytest.fixture
def s3() -> FakeS3:
    fake = FakeS3()
    with patch(
        "fleetmule_core.integrations.s3.s3_service.get_s3_service", return_value=fake
    ):
        yield fake


async def _link(redis: FakeRedis, **overrides: Any) -> dict[str, Any]:
    kwargs = {
        "principal": PRINCIPAL,
        "filename": "cab-card.pdf",
        "content_type": "application/pdf",
        "base_url": "https://api.example.com",
    } | overrides
    return await file_bridge.create_upload(redis, **kwargs)


async def _staged(redis: FakeRedis, s3: FakeS3, content: bytes = b"%PDF-1.4") -> str:
    link = await _link(redis)
    await file_bridge.receive_upload(
        redis, s3, upload_id=link["upload_id"], body=content
    )
    return link["upload_id"]


async def _resolve(redis, s3, ref, principal=PRINCIPAL, remaining=None):
    kwargs = {} if remaining is None else {"remaining": remaining}
    return await file_bridge.resolve_file_ref(
        lambda: redis, s3, principal=principal, field="file", ref=ref, **kwargs
    )


def _b64(content: bytes) -> str:
    return base64.b64encode(content).decode()


def _record(redis: FakeRedis) -> dict[str, Any]:
    (raw,) = [v for k, v in redis.kv.items() if not k.endswith(":put")]
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


class TestCurrentPrincipal:
    def test_oauth_token_is_keyed_on_lowercased_email(self):
        with signed_in_to_mcp({"email": "Owner@Example.com", "sub": "123"}):
            assert file_bridge.current_principal() == PRINCIPAL

    def test_bot_token_is_keyed_on_surface_and_sub(self):
        with signed_in_to_mcp({"sub": "42", "surface": "telegram"}):
            assert file_bridge.current_principal() == "bot:telegram:42"

    def test_no_token_is_no_principal(self):
        assert file_bridge.current_principal() is None


# ---------------------------------------------------------------------------
# Argument hygiene
# ---------------------------------------------------------------------------


class TestArgumentHygiene:
    @pytest.mark.parametrize(
        ("given", "kept"),
        [
            (" cab card.pdf ", "cab card.pdf"),
            ("/home/user/Dropbox/VKL/unit-12.pdf", "unit-12.pdf"),
            ("..\\..\\secret.pdf", "secret.pdf"),
        ],
    )
    def test_a_filename_is_cut_to_its_last_segment(self, given, kept):
        assert file_bridge._clean_filename("file", given) == kept

    @pytest.mark.parametrize(
        ("given", "says"),
        [(7, "must be a string"), ("a/", "empty"), ("x" * 256, "over 255")],
    )
    def test_an_unusable_filename_is_refused(self, given, says):
        with pytest.raises(ToolError, match=says):
            file_bridge._clean_filename("file", given)

    def test_content_type_is_normalised_or_refused(self):
        assert file_bridge._clean_content_type("f", " Image/PNG ") == "image/png"
        assert (
            file_bridge._clean_content_type("f", "text/plain; charset=utf-8")
            == "text/plain"
        )
        assert file_bridge._clean_content_type("f", None) is None
        with pytest.raises(ToolError, match="MIME type"):
            file_bridge._clean_content_type("f", "pdf")

    def test_an_undeclared_type_is_guessed_from_the_name(self):
        assert file_bridge._content_type(None, filename="front.jpg") == "image/jpeg"
        assert file_bridge._content_type(None, None, filename="a.vkl") == (
            "application/octet-stream"
        )
        assert file_bridge._content_type("image/png", filename="a.pdf") == "image/png"

    @pytest.mark.parametrize(
        "encoded",
        [
            base64.b64encode(b"\xfb\xff hello").decode(),
            "data:application/pdf;base64,"
            + base64.b64encode(b"\xfb\xff hello").decode(),
            base64.urlsafe_b64encode(b"\xfb\xff hello").decode(),
            base64.b64encode(b"\xfb\xff hello").decode().rstrip("="),
            "\n".join(base64.b64encode(b"\xfb\xff hello").decode()),
        ],
        ids=["plain", "data-url", "url-safe", "unpadded", "line-wrapped"],
    )
    def test_base64_as_models_and_tools_write_it_decodes(self, encoded):
        content, _ = file_bridge._decode_inline("file", encoded)

        assert content == b"\xfb\xff hello"

    def test_a_data_url_declares_its_type(self):
        _, declared = file_bridge._decode_inline("file", "data:Image/PNG;base64,AA==")

        assert declared == "image/png"

    def test_text_that_is_not_base64_is_refused(self):
        with pytest.raises(ToolError, match="not valid base64"):
            file_bridge._decode_inline("file", "not base64!")


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------


class TestCreateUpload:
    async def test_link_is_on_the_public_api_and_names_no_storage_host(self, redis):
        link = await _link(redis)

        assert link["upload_url"] == (
            f"https://api.example.com/api/v1/public/uploads/{link['upload_id']}"
        )
        assert link["method"] == "PUT"
        assert "amazonaws" not in json.dumps(link)
        assert link["upload_id"] in link["next_step"]

    async def test_redis_holds_a_digest_not_the_working_id(self, redis):
        link = await _link(redis)

        (key,) = redis.kv
        assert link["upload_id"] not in key
        assert link["upload_id"] not in json.dumps(redis.kv)
        assert redis.ttls[key] == file_bridge.UPLOAD_TTL_SECONDS


class TestPublicBaseUrl:
    def test_the_configured_url_wins(self, monkeypatch):
        monkeypatch.setattr(
            file_bridge.get_settings(), "MCP_BASE_URL", "https://api.example.com/"
        )

        assert (
            file_bridge.public_base_url("http://localhost:8000/mcp/")
            == "https://api.example.com"
        )

    def test_without_one_only_the_request_origin_is_used(self, monkeypatch):
        # The MCP app is mounted under /mcp, and its base URL carries that path.
        monkeypatch.setattr(file_bridge.get_settings(), "MCP_BASE_URL", "")

        assert (
            file_bridge.public_base_url("http://localhost:8000/mcp/")
            == "http://localhost:8000"
        )
        assert file_bridge.public_base_url(None) == ""


class TestReceiveUpload:
    async def test_stores_the_bytes_and_marks_the_link_ready(self, redis, s3):
        upload_id = await _staged(redis, s3, b"hello")

        assert list(s3.objects.values()) == [b"hello"]
        assert upload_id not in next(iter(s3.objects))
        assert _record(redis)["status"] == "ready"
        assert _record(redis)["size"] == 5

    async def test_a_link_takes_one_file_and_says_so(self, redis, s3):
        upload_id = await _staged(redis, s3)

        with pytest.raises(file_bridge.UploadRefused) as exc:
            await file_bridge.receive_upload(
                redis, s3, upload_id=upload_id, body=b"again"
            )

        assert (exc.value.status_code, exc.value.detail) == (
            409,
            file_bridge.ALREADY_UPLOADED,
        )

    async def test_an_unknown_link_is_404(self, redis, s3):
        with pytest.raises(file_bridge.UploadRefused) as exc:
            await file_bridge.receive_upload(redis, s3, upload_id="nope", body=b"x")

        assert (exc.value.status_code, exc.value.detail) == (
            404,
            file_bridge.UNKNOWN_LINK,
        )

    async def test_an_upload_already_in_flight_is_refused(self, redis, s3):
        link = await _link(redis)
        # What a first, still-running request holds while its bytes are stored.
        digest = file_bridge._digest(link["upload_id"])
        await redis.set(file_bridge._CLAIM_KEY.format(digest=digest), "1", nx=True)

        with pytest.raises(file_bridge.UploadRefused) as exc:
            await file_bridge.receive_upload(
                redis, s3, upload_id=link["upload_id"], body=b"second"
            )

        assert (exc.value.status_code, exc.value.detail) == (
            409,
            file_bridge.UPLOAD_IN_PROGRESS,
        )
        assert s3.objects == {}

    async def test_empty_body_is_refused_and_the_link_stays_usable(self, redis, s3):
        link = await _link(redis)
        with pytest.raises(file_bridge.UploadRefused) as exc:
            await file_bridge.receive_upload(
                redis, s3, upload_id=link["upload_id"], body=b""
            )
        assert exc.value.status_code == 422

        await file_bridge.receive_upload(
            redis, s3, upload_id=link["upload_id"], body=b"ok"
        )

    async def test_a_failed_store_releases_the_claim_for_a_retry(self, redis, s3):
        link = await _link(redis)
        s3.fail_uploads = True
        with pytest.raises(file_bridge.UploadRefused) as exc:
            await file_bridge.receive_upload(
                redis, s3, upload_id=link["upload_id"], body=b"x"
            )
        assert exc.value.status_code == 503

        s3.fail_uploads = False
        size = await file_bridge.receive_upload(
            redis, s3, upload_id=link["upload_id"], body=b"x"
        )
        assert size == 1

    async def test_a_record_that_expired_mid_upload_is_not_recreated(self, redis, s3):
        link = await _link(redis)
        original = s3.upload_file

        def expire_then_store(**kwargs):
            redis.kv.clear()  # the record and the claim both expire
            redis.ttls.clear()
            return original(**kwargs)

        s3.upload_file = expire_then_store
        await file_bridge.receive_upload(
            redis, s3, upload_id=link["upload_id"], body=b"x"
        )

        assert redis.kv == {}
        assert redis.ttls == {}


class TestSweep:
    def test_deletes_staged_objects_past_their_link_and_nothing_else(self, mock_s3):
        bucket = mock_s3.list_buckets()["Buckets"][0]["Name"]
        stale = f"{file_bridge.STAGING_PREFIX}abc"
        mock_s3.put_object(Bucket=bucket, Key=stale, Body=b"s")
        mock_s3.put_object(Bucket=bucket, Key="clients/1/doc.pdf", Body=b"d")

        # Within a link's lifetime nothing goes.
        assert file_bridge.sweep_staged_uploads(mock_s3, bucket) == 0

        later = datetime.now(UTC) + timedelta(
            seconds=file_bridge.UPLOAD_TTL_SECONDS + 60
        )
        assert file_bridge.sweep_staged_uploads(mock_s3, bucket, now=later) == 1
        keys = [o["Key"] for o in mock_s3.list_objects_v2(Bucket=bucket)["Contents"]]
        assert keys == ["clients/1/doc.pdf"]

    def test_empty_prefix_is_a_no_op(self):
        s3 = MagicMock()
        s3.get_paginator.return_value.paginate.return_value = [{}]

        assert file_bridge.sweep_staged_uploads(s3, "b") == 0
        s3.delete_objects.assert_not_called()

    def test_it_runs_hourly_on_the_default_queue(self):
        import src.workers.tasks.mcp_uploads  # noqa: F401
        from src.workers.celery_app import app

        entry = app.conf.beat_schedule["sweep-mcp-uploads"]
        assert entry["task"] in app.tasks
        assert entry["schedule"] <= file_bridge.UPLOAD_TTL_SECONDS
        assert app.amqp.router.route({}, entry["task"])["queue"].name == "celery"


# ---------------------------------------------------------------------------
# Resolving file arguments
# ---------------------------------------------------------------------------


class TestResolveInline:
    async def test_inline_content_decodes(self, redis, s3):
        resolved = await _resolve(
            redis,
            s3,
            {
                "content_base64": _b64(b"%PDF"),
                "filename": " a.pdf ",
                "content_type": "application/pdf",
            },
        )

        assert resolved == file_bridge.ResolvedFile("a.pdf", b"%PDF", "application/pdf")

    async def test_type_comes_from_a_data_url_then_the_name(self, redis, s3):
        from_url = await _resolve(
            redis,
            s3,
            {"content_base64": "data:image/png;base64,AA==", "filename": "x.bin"},
        )
        from_name = await _resolve(
            redis, s3, {"content_base64": "AA==", "filename": "front.jpg"}
        )

        assert from_url.content_type == "image/png"
        assert from_name.content_type == "image/jpeg"

    @pytest.mark.parametrize(
        ("ref", "says"),
        [
            ("abc", "must be an object"),
            ({}, "exactly one"),
            ({"upload_id": "u", "content_base64": "AA=="}, "exactly one"),
            ({"content_base64": "AA=="}, "filename is required"),
            ({"content_base64": "AA==", "filename": 3}, "filename must be a string"),
            ({"content_base64": 5, "filename": "a"}, "must be a string"),
            ({"content_base64": "not base64!", "filename": "a"}, "not valid base64"),
            ({"content_base64": "AA==", "filename": "a", "content_type": 1}, "MIME"),
            ({"upload_id": 9}, "upload_id must be a string"),
        ],
    )
    async def test_malformed_refs_say_what_to_send(self, redis, s3, ref, says):
        with pytest.raises(ToolError) as exc:
            await _resolve(redis, s3, ref)

        assert says in str(exc.value)
        assert str(exc.value).startswith("file: ")

    async def test_inline_over_the_limit_points_at_the_upload_link(self, redis, s3):
        too_big = _b64(b"x" * (file_bridge.INLINE_MAX_BYTES + 1))

        with pytest.raises(ToolError, match="create_upload_link"):
            await _resolve(redis, s3, {"content_base64": too_big, "filename": "a"})

    async def test_inline_at_the_limit_is_accepted_even_line_wrapped(self, redis, s3):
        exact = _b64(b"x" * file_bridge.INLINE_MAX_BYTES)
        wrapped = "\n".join(exact[i : i + 76] for i in range(0, len(exact), 76))

        resolved = await _resolve(
            redis, s3, {"content_base64": wrapped, "filename": "a"}
        )

        assert len(resolved.content) == file_bridge.INLINE_MAX_BYTES


class TestResolveUpload:
    async def test_ready_upload_resolves_with_its_recorded_name_and_type(
        self, redis, s3
    ):
        upload_id = await _staged(redis, s3, b"bytes")

        resolved = await _resolve(redis, s3, {"upload_id": upload_id})

        assert resolved.content == b"bytes"
        assert resolved.filename == "cab-card.pdf"
        assert resolved.content_type == "application/pdf"
        assert resolved.digest is not None

    async def test_the_caller_can_rename_it_and_the_type_follows(self, redis, s3):
        link = await _link(redis, filename="scan", content_type=None)
        await file_bridge.receive_upload(
            redis, s3, upload_id=link["upload_id"], body=b"x"
        )

        resolved = await _resolve(
            redis, s3, {"upload_id": link["upload_id"], "filename": "front.png"}
        )

        assert (resolved.filename, resolved.content_type) == ("front.png", "image/png")

    async def test_another_principal_gets_not_found(self, redis, s3):
        upload_id = await _staged(redis, s3)

        with pytest.raises(ToolError, match="not found or has expired"):
            await _resolve(
                redis, s3, {"upload_id": upload_id}, principal="oauth:other@x.com"
            )

    async def test_unknown_id_reads_like_another_principals(self, redis, s3):
        upload_id = await _staged(redis, s3)
        messages = []
        for ref, principal in (
            ({"upload_id": "nope"}, PRINCIPAL),
            ({"upload_id": upload_id}, "oauth:other@x.com"),
        ):
            with pytest.raises(ToolError) as exc:
                await _resolve(redis, s3, ref, principal=principal)
            messages.append(str(exc.value))

        assert messages[0] == messages[1]

    async def test_no_principal_is_refused_without_a_lookup(self, s3):
        def no_redis():
            raise AssertionError("looked up an upload for an anonymous call")

        with pytest.raises(ToolError, match="not found"):
            await file_bridge.resolve_file_ref(
                no_redis, s3, principal=None, field="file", ref={"upload_id": "u"}
            )

    async def test_link_with_nothing_uploaded_says_to_send_first(self, redis, s3):
        link = await _link(redis)

        with pytest.raises(ToolError, match="Send the file bytes"):
            await _resolve(redis, s3, {"upload_id": link["upload_id"]})

    async def test_over_the_call_budget_is_refused_before_download(self, redis, s3):
        upload_id = await _staged(redis, s3, b"0123456789")
        s3.download_file = lambda key: pytest.fail("downloaded an oversized file")

        with pytest.raises(ToolError, match="in total"):
            await _resolve(redis, s3, {"upload_id": upload_id}, remaining=9)


class TestStoreUnavailable:
    async def test_lookup_failure_names_no_host(self, s3):
        with pytest.raises(ToolError) as exc:
            await _resolve(FailingRedis(), s3, {"upload_id": "u"})

        assert str(exc.value) == file_bridge._UNAVAILABLE

    @pytest.mark.parametrize(
        "make_redis",
        [
            lambda: FailingRedis(),
            lambda: (_ for _ in ()).throw(file_bridge.StagingUnavailable("no url")),
        ],
        ids=["redis-down", "redis-not-configured"],
    )
    async def test_link_failure_names_no_host(self, make_redis):
        with (
            patch.object(file_bridge, "make_redis", side_effect=make_redis),
            signed_in_to_mcp(OWNER),
        ):
            async with Client(_server()) as client:
                with pytest.raises(ToolError) as exc:
                    await client.call_tool("create_upload_link", {"filename": "a"})

        assert "redis" not in str(exc.value).lower()
        assert file_bridge._UNAVAILABLE in str(exc.value)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class TestSchemaRewrite:
    def test_field_kinds(self):
        binary = {"type": "string", "contentMediaType": "application/octet-stream"}
        kind = file_bridge._file_field_kind

        assert kind(binary) == "one"
        assert kind({"anyOf": [binary, {"type": "null"}]}) == "one"
        assert kind({"type": "array", "items": binary}) == "many"
        assert kind({"type": "string"}) is None

    def test_own_description_is_kept_ahead_of_the_shapes(self):
        swapped = file_bridge._swap_binary(
            {
                "type": "string",
                "contentMediaType": "application/octet-stream",
                "title": "Front",
                "description": "Front of CDL image",
            }
        )

        assert swapped["title"] == "Front"
        assert swapped["description"].startswith("Front of CDL image. The file.")
        assert set(swapped["properties"]) == {
            "upload_id",
            "content_base64",
            "filename",
            "content_type",
        }

    def test_limits_in_the_prose_match_the_constants(self):
        kb = f"{file_bridge.INLINE_MAX_BYTES // 1024} KB"

        assert kb in file_bridge.FILE_REF_SCHEMA["description"]
        assert kb in file_bridge.create_upload_link.__doc__
        assert "an hour" in file_bridge.create_upload_link.__doc__
        assert file_bridge.UPLOAD_TTL_SECONDS == 60 * 60


class TestRedaction:
    def test_inline_content_is_replaced_by_its_size_at_any_depth(self):
        args = {
            "file": {"content_base64": _b64(b"x" * 300), "filename": "a.pdf"},
            "files": [
                {"content_base64": "data:image/png;base64," + _b64(b"y" * 6)},
                {"upload_id": "u"},
            ],
            "entity_id": 7,
        }

        redacted = file_bridge.redact_inline_content(args)

        assert redacted["file"] == {
            "content_base64": "[300 bytes inline]",
            "filename": "a.pdf",
        }
        assert redacted["files"][0] == {"content_base64": "[6 bytes inline]"}
        assert redacted["files"][1] == {"upload_id": "u"}
        assert redacted["entity_id"] == 7

    def test_the_tool_call_log_uses_it(self):
        from src.mcp.logging_middleware import ToolCallLoggingMiddleware

        safe = ToolCallLoggingMiddleware()._sanitize(
            {"file": {"content_base64": _b64(b"secret doc"), "filename": "a"}}
        )

        assert "secret" not in json.dumps(safe)
        assert safe["file"]["content_base64"] == "[10 bytes inline]"


# ---------------------------------------------------------------------------
# End to end through a real FastMCP proxy
# ---------------------------------------------------------------------------


class _JsonBody(BaseModel):
    name: str


def _app() -> FastAPI:
    app = FastAPI()

    @app.post("/c/{cid}/upload", operation_id="upload_one", tags=["agent:t"])
    async def upload_one(
        cid: int,
        file: UploadFile = File(...),
        kind: str = Form(...),
        flag: bool = Form(False),
        count: int = Form(0),
        labels: list[str] = Form([]),
        back: UploadFile | None = File(None),
    ):
        if kind == "reject":
            raise HTTPException(status_code=422, detail="bad kind")
        return {
            "cid": cid,
            "filename": file.filename,
            "content_type": file.content_type,
            "content": (await file.read()).decode(),
            "kind": kind,
            "flag": flag,
            "count": count,
            "labels": labels,
            "back": None if back is None else (await back.read()).decode(),
        }

    @app.post("/c/{cid}/bulk", operation_id="upload_many", tags=["agent:t"])
    async def upload_many(cid: int, files: list[UploadFile] = File(...)):
        return {"names": [f.filename for f in files]}

    @app.post("/c/{cid}/json", operation_id="plain_json", tags=["agent:t"])
    async def plain_json(cid: int, body: _JsonBody):
        return {"name": body.name}

    return app


def _server() -> FastMCP:
    bridge = file_bridge.FileBridge()
    server = FastMCP.from_fastapi(
        _app(),
        httpx_client_kwargs={
            "event_hooks": {
                "request": [bridge.rewrite_multipart_request],
                "response": [file_bridge.release_consumed_uploads],
            }
        },
    )
    bridge.install(server)
    return server


async def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    async with Client(_server()) as client:
        result = await client.call_tool(name, args)
    return result.structured_content


def _inline(content: bytes, filename: str = "a.pdf") -> dict[str, str]:
    return {"content_base64": _b64(content), "filename": filename}


class TestEndToEnd:
    async def test_tools_advertise_file_refs_and_the_upload_tool_exists(self):
        async with Client(_server()) as client:
            tools = {t.name: t for t in await client.list_tools()}

        assert "create_upload_link" in tools
        file_schema = tools["upload_one"].inputSchema["properties"]["file"]
        assert "upload_id" in file_schema["properties"]
        assert "contentMediaType" not in json.dumps(tools["upload_one"].inputSchema)
        assert "upload_id" in json.dumps(
            tools["upload_many"].inputSchema["properties"]["files"]
        )

    async def test_inline_file_and_typed_form_fields_reach_the_route(self, s3):
        result = await _call(
            "upload_one",
            {
                "cid": 5,
                "file": _inline(b"PDFDATA", "card.pdf"),
                "kind": "Medical Card",
                "flag": True,
                "count": 3,
                "labels": ["front", "2026"],
            },
        )

        assert result == {
            "cid": 5,
            "filename": "card.pdf",
            "content_type": "application/pdf",
            "content": "PDFDATA",
            "kind": "Medical Card",
            "flag": True,
            "count": 3,
            "labels": ["front", "2026"],
            "back": None,
        }

    async def test_optional_file_travels_when_given(self, s3):
        result = await _call(
            "upload_one",
            {"cid": 1, "file": _inline(b"F"), "back": _inline(b"B"), "kind": "k"},
        )

        assert (result["content"], result["back"]) == ("F", "B")

    async def test_list_field_sends_each_file_as_its_own_part(self, s3):
        result = await _call(
            "upload_many",
            {"cid": 1, "files": [_inline(b"1", "one.pdf"), _inline(b"2", "two.pdf")]},
        )

        assert result == {"names": ["one.pdf", "two.pdf"]}

    async def test_a_single_file_where_a_list_is_expected_is_refused(self, s3):
        with pytest.raises(ToolError, match="files: must be a list"):
            await _call("upload_many", {"cid": 1, "files": _inline(b"1")})

    async def test_the_budget_spans_every_file_in_the_call(self, s3):
        with patch.object(file_bridge, "CALL_MAX_BYTES", 3):
            with pytest.raises(ToolError, match="in total"):
                await _call(
                    "upload_many",
                    {"cid": 1, "files": [_inline(b"12"), _inline(b"34")]},
                )

            # Each file alone fits, so it was the sum that was refused.
            assert await _call("upload_many", {"cid": 1, "files": [_inline(b"12")]})

    async def test_staged_upload_is_filed_and_then_released(self, redis, s3):
        upload_id = await _staged(redis, s3, b"STAGED")

        with signed_in_to_mcp(OWNER):
            result = await _call(
                "upload_one", {"cid": 1, "file": {"upload_id": upload_id}, "kind": "k"}
            )

        assert result["content"] == "STAGED"
        assert result["filename"] == "cab-card.pdf"
        assert s3.objects == {}
        assert redis.kv == {}

    async def test_a_failed_call_keeps_the_upload_for_a_retry(self, redis, s3):
        upload_id = await _staged(redis, s3, b"STAGED")

        with signed_in_to_mcp(OWNER):
            with pytest.raises(ToolError, match="422"):
                await _call(
                    "upload_one",
                    {"cid": 1, "file": {"upload_id": upload_id}, "kind": "reject"},
                )
            retried = await _call(
                "upload_one", {"cid": 1, "file": {"upload_id": upload_id}, "kind": "k"}
            )

        assert retried["content"] == "STAGED"

    async def test_unresolvable_ref_reaches_the_model_as_what_to_do(self, redis, s3):
        with signed_in_to_mcp(OWNER):
            with pytest.raises(ToolError, match="create_upload_link"):
                await _call(
                    "upload_one", {"cid": 1, "file": {"upload_id": "nope"}, "kind": "k"}
                )

    async def test_json_routes_are_untouched(self, s3):
        assert await _call("plain_json", {"cid": 1, "name": "x"}) == {"name": "x"}


class TestCreateUploadLinkTool:
    async def test_needs_a_signed_in_caller(self, redis):
        async with Client(_server()) as client:
            with pytest.raises(ToolError, match="Sign in"):
                await client.call_tool("create_upload_link", {"filename": "a.pdf"})

    async def test_binds_the_link_to_the_caller(self, redis, s3):
        with signed_in_to_mcp(OWNER):
            async with Client(_server()) as client:
                result = await client.call_tool(
                    "create_upload_link",
                    {
                        "filename": "/tmp/VKL/unit 12.pdf",
                        "content_type": "Application/PDF",
                    },
                )
        link = result.structured_content

        assert _record(redis)["principal"] == PRINCIPAL
        assert _record(redis)["filename"] == "unit 12.pdf"
        assert _record(redis)["content_type"] == "application/pdf"
        await file_bridge.receive_upload(
            redis, s3, upload_id=link["upload_id"], body=b"x"
        )
        resolved = await _resolve(redis, s3, {"upload_id": link["upload_id"]})
        assert resolved.content == b"x"

    async def test_refuses_an_unusable_name_before_minting(self, redis):
        with signed_in_to_mcp(OWNER):
            async with Client(_server()) as client:
                with pytest.raises(ToolError, match="create_upload_link: filename"):
                    await client.call_tool("create_upload_link", {"filename": "  "})

        assert redis.kv == {}
