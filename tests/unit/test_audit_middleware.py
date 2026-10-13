"""Unit tests for src/middleware/audit_middleware.py."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_MODULE = "src.middleware.audit_middleware"


# ---------------------------------------------------------------------------
# ASGI helpers
# ---------------------------------------------------------------------------


def _make_http_scope(
    path: str = "/api/v1/carriers/1/drivers",
    method: str = "POST",
) -> dict[str, Any]:
    return {
        "type": "http",
        "method": method,
        "path": path,
    }


def _make_lifespan_scope() -> dict[str, Any]:
    return {"type": "lifespan"}


async def _noop_receive() -> dict:
    return {}


class _CollectingSend:
    """Captures all ASGI send events."""

    def __init__(self, status: int = 201) -> None:
        self._status = status
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict) -> None:
        self.events.append(event)


def _make_fake_app(status: int = 201, body: bytes = b"") -> Any:
    """Return an async ASGI callable that sends a response.start + body."""

    async def _app(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    return _app


# ---------------------------------------------------------------------------
# Tests for _infer_action
# ---------------------------------------------------------------------------


class TestInferAction:
    """Tests for the _infer_action helper function."""

    def test_post_to_collection_creates(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "drivers")
        assert result == ("driver.created", "driver", None)

    def test_patch_to_resource_updates(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("PATCH", "drivers/42")
        assert result == ("driver.updated", "driver", "42")

    def test_put_to_resource_updates(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("PUT", "drivers/42")
        assert result == ("driver.updated", "driver", "42")

    def test_delete_to_resource_deletes(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("DELETE", "vehicles/7")
        assert result == ("vehicle.deleted", "vehicle", "7")

    def test_special_action_terminate_driver(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "drivers/5/terminate")
        assert result == ("driver.terminated", "driver", "5")

    def test_special_action_restore_driver(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "drivers/3/restore")
        assert result == ("driver.restored", "driver", "3")

    def test_special_action_reactivate_driver(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "drivers/8/reactivate")
        assert result == ("driver.reactivated", "driver", "8")

    def test_special_action_archive_vehicle(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "vehicles/10/archive")
        assert result == ("vehicle.archived", "vehicle", "10")

    def test_special_action_advance_candidate(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "candidates/99/advance")
        # A candidate is filed as a driver (ENG-947); the action keeps its name.
        assert result == ("candidate.advanced", "driver", "99")

    def test_special_action_reject_candidate(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "candidates/99/reject")
        assert result == ("candidate.rejected", "driver", "99")

    def test_a_candidate_route_targets_the_driver(self):
        from src.middleware.audit_middleware import _infer_action

        assert _infer_action("PATCH", "candidates/7") == (
            "candidate.updated",
            "driver",
            "7",
        )

    def test_special_action_pause_scheduled_task(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "scheduled-tasks/4/pause")
        assert result == ("scheduled_task.paused", "scheduled_task", "4")

    def test_special_action_resume_scheduled_task(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "scheduled-tasks/4/resume")
        assert result == ("scheduled_task.resumed", "scheduled_task", "4")

    def test_nested_resource_extracts_innermost(self):
        """vehicles/7/pm-schedules/3 → target_type=pm_schedule, target_id=3"""
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("PATCH", "vehicles/7/pm-schedules/3")
        assert result is not None
        action, target_type, target_id = result
        assert target_type == "pm_schedule"
        assert target_id == "3"
        assert action == "pm_schedule.updated"

    def test_hyphen_normalized_to_underscore(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "scheduled-tasks")
        assert result is not None
        _, target_type, _ = result
        assert target_type == "scheduled_task"

    def test_returns_none_for_empty_path(self):
        from src.middleware.audit_middleware import _infer_action

        result = _infer_action("POST", "")
        assert result is None


# ---------------------------------------------------------------------------
# Tests for _extract_from_response
# ---------------------------------------------------------------------------


class TestExtractFromResponse:
    """Tests for the _extract_from_response helper function."""

    def test_returns_none_none_for_empty_bytes(self):
        from src.middleware.audit_middleware import _extract_from_response

        assert _extract_from_response(b"") == (None, None)

    def test_returns_none_none_for_invalid_json(self):
        from src.middleware.audit_middleware import _extract_from_response

        assert _extract_from_response(b"not json") == (None, None)

    def test_returns_none_none_for_json_array(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        assert _extract_from_response(json.dumps([1, 2, 3]).encode()) == (None, None)

    def test_extracts_id_from_response(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 42}).encode()
        target_id, label = _extract_from_response(body)
        assert target_id == "42"
        assert label is None

    def test_extracts_first_last_name_label(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 5, "first_name": "John", "last_name": "Doe"}).encode()
        target_id, label = _extract_from_response(body)
        assert target_id == "5"
        assert label == "John Doe"

    def test_extracts_first_name_only(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 5, "first_name": "John"}).encode()
        _, label = _extract_from_response(body)
        assert label == "John"

    def test_extracts_last_name_only(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 5, "last_name": "Doe"}).encode()
        _, label = _extract_from_response(body)
        assert label == "Doe"

    def test_extracts_name_field(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 7, "name": "Truck A"}).encode()
        target_id, label = _extract_from_response(body)
        assert target_id == "7"
        assert label == "Truck A"

    def test_extracts_title_field(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 3, "title": "Oil Change"}).encode()
        _, label = _extract_from_response(body)
        assert label == "Oil Change"

    def test_extracts_unit_number_field(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 8, "unit_number": "VH-001"}).encode()
        _, label = _extract_from_response(body)
        assert label == "VH-001"

    def test_extracts_document_type_field(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 9, "document_type": "CDL"}).encode()
        _, label = _extract_from_response(body)
        assert label == "CDL"

    def test_name_takes_priority_over_title(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 1, "name": "Primary", "title": "Secondary"}).encode()
        _, label = _extract_from_response(body)
        assert label == "Primary"

    def test_first_last_name_takes_priority_over_name(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps(
            {"id": 1, "first_name": "Jane", "last_name": "Smith", "name": "Other"}
        ).encode()
        _, label = _extract_from_response(body)
        assert label == "Jane Smith"

    def test_returns_none_id_when_no_id_field(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"name": "Acme"}).encode()
        target_id, label = _extract_from_response(body)
        assert target_id is None
        assert label == "Acme"

    def test_id_stringified(self):
        import json

        from src.middleware.audit_middleware import _extract_from_response

        body = json.dumps({"id": 123}).encode()
        target_id, _ = _extract_from_response(body)
        assert target_id == "123"
        assert isinstance(target_id, str)


# ---------------------------------------------------------------------------
# Tests for _should_skip
# ---------------------------------------------------------------------------


class TestShouldSkip:
    """Tests for the _should_skip helper."""

    def test_skips_search_suffix(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("drivers/search") is True

    def test_skips_presign_suffix(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("documents/presign") is True

    def test_skips_scan_cdl_suffix(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("drivers/scan-cdl") is True

    def test_skips_generate_suffix(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("documents/generate") is True

    def test_skips_vin_decode_suffix(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("vehicles/vin-decode") is True

    def test_skips_scan_registration_suffix(self):
        """The cab card scan reads a document and writes nothing."""
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("vehicles/scan-registration") is True

    def test_does_not_skip_normal_path(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("drivers") is False

    def test_does_not_skip_driver_with_id(self):
        from src.middleware.audit_middleware import _should_skip

        assert _should_skip("drivers/42") is False


# ---------------------------------------------------------------------------
# Tests for AuditMiddleware
# ---------------------------------------------------------------------------


class TestAuditMiddleware:
    """Tests for the AuditMiddleware ASGI class."""

    async def test_passes_through_non_http_scope(self):
        """Lifespan scope is forwarded unchanged."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = AsyncMock()
        middleware = AuditMiddleware(inner)
        scope = _make_lifespan_scope()

        await middleware(scope, _noop_receive, AsyncMock())

        inner.assert_awaited_once()

    async def test_passes_through_get_request(self):
        """GET requests are not audited — forwarded as-is."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(200)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="GET")

        with patch(f"{_MODULE}.asyncio.create_task") as mock_task:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_task.assert_not_called()

    async def test_passes_through_non_carrier_route(self):
        """Non-carrier routes (e.g. /auth) are not audited."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(200)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/auth/login", method="POST")

        with patch(f"{_MODULE}.asyncio.create_task") as mock_task:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_task.assert_not_called()

    async def test_skips_non_mutation_post_routes(self):
        """POST to /search suffix is skipped."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(200)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(
            path="/api/v1/carriers/1/drivers/search", method="POST"
        )

        with patch(f"{_MODULE}.asyncio.create_task") as mock_task:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_task.assert_not_called()

    async def test_does_not_audit_on_4xx_response(self):
        """Failed requests (4xx) do not produce an audit entry."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(400)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="POST")

        with patch(f"{_MODULE}.asyncio.create_task") as mock_task:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_task.assert_not_called()

    async def test_does_not_audit_on_5xx_response(self):
        """Server errors (5xx) do not produce an audit entry."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(500)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="POST")

        with patch(f"{_MODULE}.asyncio.create_task") as mock_task:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_task.assert_not_called()

    async def test_creates_task_on_successful_mutation(self):
        """Successful POST on carrier route triggers asyncio.create_task."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(201)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/42/drivers", method="POST")

        with (
            patch(f"{_MODULE}.asyncio.create_task") as mock_task,
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={
                    "user_id": 7,
                    "user_email": "alice@example.com",
                    "request_id": "req-1",
                },
            ),
        ):
            await middleware(scope, _noop_receive, _CollectingSend(201))

        mock_task.assert_called_once()

    async def test_creates_task_on_successful_delete(self):
        """Successful DELETE on carrier route triggers asyncio.create_task."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(204)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/vehicles/7", method="DELETE")

        with (
            patch(f"{_MODULE}.asyncio.create_task") as mock_task,
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={},
            ),
        ):
            await middleware(scope, _noop_receive, _CollectingSend(204))

        mock_task.assert_called_once()

    async def test_reads_user_context_from_contextvars(self):
        """user_id and user_email are read from structlog contextvars."""
        from src.middleware.audit_middleware import AuditMiddleware, _write_audit_entry

        inner = _make_fake_app(200)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/5/drivers/3", method="PATCH")

        def fake_create_task(coro):
            # Capture the coroutine kwargs by inspecting the coroutine
            # We'll inspect via side_effect on _write_audit_entry instead
            coro.close()  # avoid "coroutine was never awaited" warning
            return MagicMock()

        with (
            patch(f"{_MODULE}.asyncio.create_task", side_effect=fake_create_task),
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={
                    "user_id": 99,
                    "user_email": "bob@example.com",
                    "request_id": "abc-123",
                },
            ),
            patch(f"{_MODULE}._write_audit_entry") as mock_write,
        ):
            await middleware(scope, _noop_receive, _CollectingSend(200))

        # _write_audit_entry should have been passed as a coroutine to create_task
        mock_write.assert_called_once()
        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["actor_user_id"] == 99
        assert call_kwargs["actor_name"] == "bob@example.com"
        assert call_kwargs["client_id"] == 5
        assert call_kwargs["action"] == "driver.updated"
        assert call_kwargs["target_type"] == "driver"
        assert call_kwargs["target_id"] == "3"

    async def test_uses_system_as_actor_name_when_no_email(self):
        """When user_email is absent in contextvars, actor_name defaults to 'system'."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(201)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="POST")

        with (
            patch(f"{_MODULE}.asyncio.create_task"),
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={},
            ),
            patch(f"{_MODULE}._write_audit_entry") as mock_write,
        ):
            await middleware(scope, _noop_receive, _CollectingSend(201))

        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["actor_name"] == "system"

    async def test_passes_target_label_from_response_body(self):
        """target_label is extracted from response JSON and forwarded to _write_audit_entry."""
        import json as _json

        from src.middleware.audit_middleware import AuditMiddleware

        body = _json.dumps(
            {"id": 10, "first_name": "Alice", "last_name": "Smith"}
        ).encode()
        inner = _make_fake_app(201, body=body)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="POST")

        def fake_create_task(coro):
            coro.close()
            return MagicMock()

        with (
            patch(f"{_MODULE}.asyncio.create_task", side_effect=fake_create_task),
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={"user_id": 1, "user_email": "a@b.com"},
            ),
            patch(f"{_MODULE}._write_audit_entry") as mock_write,
        ):
            await middleware(scope, _noop_receive, _CollectingSend(201))

        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["target_label"] == "Alice Smith"

    async def test_resolves_target_id_from_response_on_post(self):
        """For POST creates, target_id is taken from response body 'id' when URL has none."""
        import json as _json

        from src.middleware.audit_middleware import AuditMiddleware

        body = _json.dumps({"id": 99, "name": "Carrier Trucking"}).encode()
        inner = _make_fake_app(201, body=body)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="POST")

        def fake_create_task(coro):
            coro.close()
            return MagicMock()

        with (
            patch(f"{_MODULE}.asyncio.create_task", side_effect=fake_create_task),
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={"user_id": 1, "user_email": "a@b.com"},
            ),
            patch(f"{_MODULE}._write_audit_entry") as mock_write,
        ):
            await middleware(scope, _noop_receive, _CollectingSend(201))

        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["target_id"] == "99"
        assert call_kwargs["target_label"] == "Carrier Trucking"

    async def test_target_id_from_url_not_overridden_by_response(self):
        """For PATCH/PUT/DELETE, existing URL target_id is not replaced by response id."""
        import json as _json

        from src.middleware.audit_middleware import AuditMiddleware

        body = _json.dumps({"id": 999, "name": "Updated Name"}).encode()
        inner = _make_fake_app(200, body=body)
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers/42", method="PATCH")

        def fake_create_task(coro):
            coro.close()
            return MagicMock()

        with (
            patch(f"{_MODULE}.asyncio.create_task", side_effect=fake_create_task),
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={"user_id": 1, "user_email": "a@b.com"},
            ),
            patch(f"{_MODULE}._write_audit_entry") as mock_write,
        ):
            await middleware(scope, _noop_receive, _CollectingSend(200))

        call_kwargs = mock_write.call_args[1]
        # URL-derived id "42" must not be replaced by response id "999"
        assert call_kwargs["target_id"] == "42"

    async def test_passes_none_target_label_when_response_body_empty(self):
        """When response body is empty, target_label is None."""
        from src.middleware.audit_middleware import AuditMiddleware

        inner = _make_fake_app(201, body=b"")
        middleware = AuditMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/carriers/1/drivers", method="POST")

        def fake_create_task(coro):
            coro.close()
            return MagicMock()

        with (
            patch(f"{_MODULE}.asyncio.create_task", side_effect=fake_create_task),
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={"user_id": 1, "user_email": "a@b.com"},
            ),
            patch(f"{_MODULE}._write_audit_entry") as mock_write,
        ):
            await middleware(scope, _noop_receive, _CollectingSend(201))

        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["target_label"] is None


# ---------------------------------------------------------------------------
# The carrier itself and member role changes (ENG-999)
# ---------------------------------------------------------------------------


async def _written(path: str, method: str, *, status: int = 200, body: bytes = b""):
    """Run one request through the middleware; return what it would write."""
    from src.middleware.audit_middleware import AuditMiddleware

    middleware = AuditMiddleware(_make_fake_app(status, body=body))

    def fake_create_task(coro):
        coro.close()
        return MagicMock()

    with (
        patch(f"{_MODULE}.asyncio.create_task", side_effect=fake_create_task),
        patch(
            f"{_MODULE}.structlog.contextvars.get_contextvars",
            return_value={"user_id": 7, "user_email": "ops@example.com"},
        ),
        patch(f"{_MODULE}._write_audit_entry") as mock_write,
    ):
        await middleware(
            _make_http_scope(path=path, method=method),
            _noop_receive,
            _CollectingSend(status),
        )
    return mock_write.call_args[1] if mock_write.called else None


class TestCarrierItselfIsAudited:
    """``/api/v1/carriers`` and ``/api/v1/carriers/{id}`` had no sub-path, so the
    route pattern never matched them and creating, editing or deleting a carrier
    left no entry."""

    async def test_create_takes_the_new_carriers_id_from_the_response(self):
        written = await _written(
            "/api/v1/carriers/",
            "POST",
            status=201,
            body=b'{"id": 31, "name": "Forward Trucking"}',
        )
        assert written is not None
        assert (written["action"], written["target_type"]) == (
            "carrier.created",
            "carrier",
        )
        assert written["target_id"] == "31"
        assert written["client_id"] == 31
        assert written["target_label"] == "Forward Trucking"

    async def test_create_without_trailing_slash(self):
        written = await _written(
            "/api/v1/carriers", "POST", status=201, body=b'{"id": 4}'
        )
        assert written["action"] == "carrier.created"
        assert written["client_id"] == 4

    async def test_update(self):
        written = await _written(
            "/api/v1/carriers/12", "PATCH", body=b'{"id": 12, "name": "X"}'
        )
        assert (written["action"], written["target_id"], written["client_id"]) == (
            "carrier.updated",
            "12",
            12,
        )

    async def test_delete(self):
        written = await _written(
            "/api/v1/carriers/12",
            "DELETE",
            body=b'{"deactivated_user_ids": [], "caller_deactivated": false}',
        )
        assert (written["action"], written["target_id"], written["client_id"]) == (
            "carrier.deleted",
            "12",
            12,
        )

    async def test_a_refused_write_is_not_recorded(self):
        assert await _written("/api/v1/carriers/12", "DELETE", status=403) is None

    async def test_reads_and_other_prefixes_are_left_alone(self):
        assert await _written("/api/v1/carriers/12", "GET") is None
        assert await _written("/api/v1/carriers-export", "POST") is None
        assert await _written("/api/v1/admin/carriers/12", "PATCH") is None

    async def test_a_route_that_recorded_its_own_entry_is_not_recorded_twice(self):
        from src.middleware.audit_middleware import AuditMiddleware

        middleware = AuditMiddleware(_make_fake_app(200))
        with (
            patch(f"{_MODULE}.asyncio.create_task") as mock_task,
            patch(
                f"{_MODULE}.structlog.contextvars.get_contextvars",
                return_value={"user_id": 7, "_audit_recorded": True},
            ),
        ):
            await middleware(
                _make_http_scope(path="/api/v1/carriers/12", method="DELETE"),
                _noop_receive,
                _CollectingSend(200),
            )
        mock_task.assert_not_called()

    async def test_nested_routes_keep_their_inference(self):
        written = await _written("/api/v1/carriers/5/drivers/3", "PATCH")
        assert (written["action"], written["target_id"], written["client_id"]) == (
            "driver.updated",
            "3",
            5,
        )


class TestMemberRoleChangesAreNamed:
    """Read generically, a role grant was ``role.created`` — the same action as a
    custom role being created — and a revoke was ``<role_name>.deleted``."""

    def test_assign(self):
        from src.middleware.audit_middleware import _infer_action

        assert _infer_action("POST", "members/9/roles") == (
            "member.role_assigned",
            "user",
            "9",
        )

    def test_revoke(self):
        from src.middleware.audit_middleware import _infer_action

        assert _infer_action("DELETE", "members/9/roles/carrier_admin") == (
            "member.role_revoked",
            "user",
            "9",
        )

    def test_custom_roles_are_unchanged(self):
        from src.middleware.audit_middleware import _infer_action

        assert _infer_action("POST", "roles") == ("role.created", "role", None)
        assert _infer_action("PUT", "roles/4") == ("role.updated", "role", "4")
        assert _infer_action("DELETE", "roles/4") == ("role.deleted", "role", "4")
