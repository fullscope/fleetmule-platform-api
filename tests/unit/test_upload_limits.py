"""Upload hardening helpers (ENG-1041): names, types, sizes, scans, bodies."""

from __future__ import annotations

import io
from unittest.mock import patch

import pytest
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from httpx import ASGITransport, AsyncClient
from starlette.datastructures import Headers

from src.middleware.body_size import BodySizeLimitMiddleware
from src.utils.filenames import (
    MAX_FILENAME_BYTES,
    sanitize_filename,
    storable_mime_type,
)
from src.utils.uploads import read_upload, require_scannable


class TestFilenameCap:
    def test_a_long_name_is_cut_and_keeps_its_extension(self):
        name = sanitize_filename("a" * 300 + ".pdf")
        assert name.endswith(".pdf")
        assert len(name.encode()) <= MAX_FILENAME_BYTES

    def test_multibyte_names_are_capped_in_bytes(self):
        name = sanitize_filename("\U0001f600" * 300 + ".jpg")
        assert len(name.encode()) <= MAX_FILENAME_BYTES
        assert name.endswith(".jpg")
        name.encode().decode()  # no character cut in half

    def test_an_ordinary_name_is_unchanged(self):
        assert sanitize_filename("cdl_front.jpg") == "cdl_front.jpg"

    def test_traversal_is_still_stripped(self):
        assert sanitize_filename("../../etc/passwd") == "passwd"


class TestStorableMimeType:
    def test_a_type_longer_than_the_column_falls_back(self):
        assert storable_mime_type("application/" + "x" * 200) == (
            "application/octet-stream"
        )

    def test_an_ordinary_type_is_kept(self):
        assert storable_mime_type("image/png") == "image/png"

    def test_none_falls_back(self):
        assert storable_mime_type(None) == "application/octet-stream"


def _upload(data: bytes, *, size: int | None = None) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename="f.bin",
        size=size,
        headers=Headers({"content-type": "application/octet-stream"}),
    )


class _CountingFile(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        out = super().read(size)
        self.bytes_read += len(out)
        return out


class TestReadUpload:
    @pytest.mark.asyncio
    async def test_a_declared_size_over_the_limit_is_refused_unread(self):
        backing = _CountingFile(b"x" * 100)
        upload = UploadFile(file=backing, filename="f", size=100)
        with pytest.raises(HTTPException) as exc:
            await read_upload(upload, max_bytes=10)
        assert exc.value.status_code == 413
        assert backing.bytes_read == 0

    @pytest.mark.asyncio
    async def test_an_undeclared_oversize_is_read_only_one_byte_past_the_limit(self):
        backing = _CountingFile(b"x" * 10_000)
        upload = UploadFile(file=backing, filename="f", size=None)
        with pytest.raises(HTTPException) as exc:
            await read_upload(upload, max_bytes=10)
        assert exc.value.status_code == 413
        assert backing.bytes_read == 11

    @pytest.mark.asyncio
    async def test_an_empty_file_is_refused(self):
        with pytest.raises(HTTPException) as exc:
            await read_upload(_upload(b"", size=0), max_bytes=10)
        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_an_empty_file_passes_when_allowed(self):
        assert await read_upload(_upload(b""), max_bytes=10, allow_empty=True) == b""

    @pytest.mark.asyncio
    async def test_a_file_at_the_limit_is_returned_whole(self):
        assert await read_upload(_upload(b"x" * 10), max_bytes=10) == b"x" * 10

    @pytest.mark.asyncio
    async def test_the_route_wording_is_kept(self):
        with pytest.raises(HTTPException) as exc:
            await read_upload(
                _upload(b"x" * 11), max_bytes=10, too_large_detail="max 10 bytes"
            )
        assert exc.value.detail == "max 10 bytes"


class TestRequireScannable:
    def test_html_is_refused_whatever_it_claims(self):
        with pytest.raises(HTTPException) as exc:
            require_scannable(b"<!DOCTYPE html><html></html>", "image/jpeg")
        assert exc.value.status_code == 400

    def test_a_zip_is_refused(self):
        with pytest.raises(HTTPException):
            require_scannable(b"PK\x03\x04" + b"\x00" * 30, "image/png")

    def test_a_jpeg_passes_on_its_bytes(self):
        assert (
            require_scannable(b"\xff\xd8\xff\xe0" + b"\x00" * 20, "text/plain")
            == "image/jpeg"
        )

    def test_heic_passes_on_its_declared_type(self):
        assert require_scannable(b"\x00\x00\x00\x18ftypheic", "image/heic") == (
            "image/heic"
        )


def _app(max_bytes: int) -> FastAPI:
    inner = FastAPI()

    @inner.post("/raw")
    async def raw(request: Request) -> dict:
        return {"size": len(await request.body())}

    inner.add_middleware(BodySizeLimitMiddleware, max_bytes=max_bytes)
    return inner


class TestBodySizeLimit:
    @pytest.mark.asyncio
    async def test_a_declared_body_over_the_limit_is_refused(self):
        async with AsyncClient(
            transport=ASGITransport(app=_app(10)), base_url="http://t"
        ) as c:
            resp = await c.post("/raw", content=b"x" * 11)
        assert resp.status_code == 413

    @pytest.mark.asyncio
    async def test_a_streamed_body_over_the_limit_is_refused(self):
        async def chunks():
            for _ in range(5):
                yield b"x" * 5

        async with AsyncClient(
            transport=ASGITransport(app=_app(10)), base_url="http://t"
        ) as c:
            resp = await c.post("/raw", content=chunks())
        assert resp.status_code == 413

    @pytest.mark.asyncio
    async def test_a_body_under_the_limit_passes(self):
        async with AsyncClient(
            transport=ASGITransport(app=_app(10)), base_url="http://t"
        ) as c:
            resp = await c.post("/raw", content=b"x" * 10)
        assert resp.status_code == 200
        assert resp.json() == {"size": 10}

    @pytest.mark.asyncio
    async def test_a_streamed_multipart_upload_over_the_limit_is_a_413(self):
        """FastAPI parses the form before the route runs; the 413 survives it."""
        inner = FastAPI()

        @inner.post("/up")
        async def up(file: UploadFile = File(...)) -> dict:
            return {"size": len(await file.read())}

        inner.add_middleware(BodySizeLimitMiddleware, max_bytes=1000)
        body = (
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n'
            b"Content-Type: application/octet-stream\r\n\r\n"
            + b"x" * 5000
            + b"\r\n--b--\r\n"
        )

        async def chunks():
            for i in range(0, len(body), 500):
                yield body[i : i + 500]

        async with AsyncClient(
            transport=ASGITransport(app=inner), base_url="http://t"
        ) as c:
            resp = await c.post(
                "/up",
                content=chunks(),
                headers={"content-type": "multipart/form-data; boundary=b"},
            )
        assert resp.status_code == 413

    @pytest.mark.asyncio
    async def test_a_streamed_body_on_an_agent_governed_route_is_a_413(self):
        """The policy middleware drains the body itself, outside FastAPI's
        exception handling; the refusal must still be a 413, not a 500."""
        pytest.importorskip("fleetmule_core.services.agent_actions")
        from src.api.agent_action import agent_action
        from src.middleware import agent_policy

        inner = FastAPI()
        reached: list[int] = []

        @inner.post(
            "/carriers/{carrier_id}/things",
            openapi_extra=agent_action("file_document"),
        )
        async def things(carrier_id: int) -> dict:
            reached.append(carrier_id)
            return {}

        inner.add_middleware(agent_policy.AgentPolicyMiddleware)
        inner.add_middleware(BodySizeLimitMiddleware, max_bytes=10)

        async def chunks():
            for _ in range(5):
                yield b"x" * 5

        drained: list[bool] = []
        real_read_body = agent_policy._read_body

        async def spy(receive):
            drained.append(True)
            return await real_read_body(receive)

        with (
            patch.object(agent_policy, "governed_carriers", return_value={1}),
            patch.object(agent_policy, "secrets_equal", return_value=True),
            patch.object(agent_policy, "_read_body", spy),
        ):
            async with AsyncClient(
                transport=ASGITransport(app=inner), base_url="http://t"
            ) as c:
                resp = await c.post(
                    "/carriers/1/things",
                    content=chunks(),
                    headers={"x-bot-api-key": "k"},
                )

        # The gate was the reader, so this is the path the finding names.
        assert drained == [True]
        assert resp.status_code == 413, resp.text
        assert resp.json() == {"detail": "Request body too large"}
        assert reached == []

    @pytest.mark.asyncio
    async def test_a_streamed_body_through_the_agent_input_check_is_a_413(
        self, monkeypatch
    ):
        """The agent-input check drains a bot-key JSON body itself, like the
        policy gate; the refusal must still be a 413 that the route never sees."""
        from types import SimpleNamespace

        from pydantic import SecretStr

        from src.api.agent_action import agent_action
        from src.middleware import agent_input

        inner = FastAPI()
        reached: list[int] = []

        @inner.patch(
            "/people/{person_id}",
            openapi_extra=agent_action(
                "update_driver", server_owned={"status": {"reason": "no"}}
            ),
        )
        async def people(person_id: int) -> dict:
            reached.append(person_id)
            return {}

        inner.add_middleware(agent_input.AgentInputMiddleware)
        inner.add_middleware(BodySizeLimitMiddleware, max_bytes=10)

        monkeypatch.setattr(
            agent_input,
            "get_settings",
            lambda: SimpleNamespace(BOT_API_KEY=SecretStr("k")),
        )
        drained: list[bool] = []
        real_read_body = agent_input._read_body

        async def spy(receive):
            drained.append(True)
            return await real_read_body(receive)

        monkeypatch.setattr(agent_input, "_read_body", spy)

        async def chunks():
            for _ in range(5):
                yield b"x" * 5

        async with AsyncClient(
            transport=ASGITransport(app=inner), base_url="http://t"
        ) as c:
            resp = await c.patch(
                "/people/1",
                content=chunks(),
                headers={"x-bot-api-key": "k", "content-type": "application/json"},
            )

        assert drained == [True]
        assert resp.status_code == 413, resp.text
        assert resp.json() == {"detail": "Request body too large"}
        assert reached == []

    def test_the_limit_wraps_every_middleware_that_reads_a_body(self):
        """``user_middleware[0]`` is the outermost layer; a body reader added
        after the limit would read past it uncounted."""
        from src.main import app
        from src.middleware.agent_input import AgentInputMiddleware

        readers: list[type] = [AgentInputMiddleware]
        try:
            from src.middleware.agent_policy import AgentPolicyMiddleware
        except ImportError:  # pragma: no cover - core without agent actions
            pass
        else:
            readers.append(AgentPolicyMiddleware)

        classes = [m.cls for m in app.user_middleware]
        limit = classes.index(BodySizeLimitMiddleware)
        present = [r for r in readers if r in classes]
        assert AgentInputMiddleware in present
        for reader in present:
            assert classes.index(reader) > limit, reader.__name__

    def test_the_app_registers_the_limit_from_settings(self):
        from src.main import app
        from src.settings import settings

        (registered,) = [
            m for m in app.user_middleware if m.cls is BodySizeLimitMiddleware
        ]
        assert registered.kwargs["max_bytes"] == settings.MAX_REQUEST_BODY_BYTES
