"""Async client for the Extend.ai Detect Form API.

Extend's ``/detect_form`` endpoint finds fillable areas in a PDF and returns
them as a JSON Schema whose properties carry ``extend_edit:*`` annotations
(field type, 0-based page index, bounding box). We use it as the *geometry*
half of the hybrid MuleSign AI Detect pipeline; Claude keeps the e-sign
semantics (signer roles, auto-fill mapping, labels). See
``overlay_extend_adapter`` for the translation into our own structures.

Deliberately hand-rolled on ``httpx`` rather than the ``extend-ai`` SDK: the
surface we need is three endpoints, and this keeps the dependency set flat.

Nothing here is wired into the detect pipeline yet (ENG-634 is client +
adapter only); ``overlay_ai_jobs`` still runs the pure-vision path.

Retention note: Extend stores uploaded files under the workspace retention
policy, so ``detect_form_from_bytes`` deletes the upload in a ``finally``
block — a signed carrier document should not outlive the run that needed it.
"""

from __future__ import annotations

import asyncio
import random
from enum import StrEnum
from typing import Any, Literal

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field

logger = structlog.get_logger(__name__)

DEFAULT_EXTENDAI_BASE_URL = "https://api.extend.ai"
DEFAULT_EXTENDAI_API_VERSION = "2026-02-09"
DEFAULT_EXTENDAI_ENGINE_VERSION = "1.0.0"
# Matches the sync endpoint's 5-minute server-side cap.
DEFAULT_EXTENDAI_TIMEOUT_SECONDS = 300.0

# Total attempts = 1 initial + MAX_RETRIES retries.
MAX_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 30.0

_UPLOAD_PATH = "/files/upload"
_DETECT_FORM_PATH = "/detect_form"
_FILES_PATH = "/files"

# ``extend_edit:*`` keys on each JSON-Schema property.
FIELD_TYPE_KEY = "extend_edit:field_type"
PAGE_INDEX_KEY = "extend_edit:page_index"
BBOX_KEY = "extend_edit:bbox"
TEXT_EDIT_OPTIONS_KEY = "extend_edit:text_edit_options"
ROW_HEIGHTS_KEY = "extend_edit:row_heights"
COLUMN_WIDTH_KEY = "extend_edit:column_width"


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class ExtendAiError(Exception):
    """Base class for every Extend.ai failure surfaced by this client."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.request_id = request_id
        super().__init__(message)


class ExtendAiAuthError(ExtendAiError):
    """401/403 — missing, revoked, or wrong-workspace API key."""


class ExtendAiRateLimited(ExtendAiError):
    """429 — carries ``retry_after`` seconds when the server supplied one."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(message, status_code=status_code, request_id=request_id)


class ExtendAiRunFailed(ExtendAiError):
    """A detection run came back with ``status: FAILED``."""

    def __init__(
        self,
        message: str,
        *,
        run_id: str | None = None,
        failure_reason: str | None = None,
        failure_message: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.failure_reason = failure_reason
        self.failure_message = failure_message
        super().__init__(message)


# --------------------------------------------------------------------------
# Response models
# --------------------------------------------------------------------------


class ExtendFieldType(StrEnum):
    """``extend_edit:field_type`` values.

    Unrecognised values degrade to ``UNKNOWN`` rather than raising: a future
    engine version adding a type must not take a whole detection run down.
    """

    TEXT = "text"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    DROPDOWN = "dropdown"
    OPTION_LIST = "optionList"
    SIGNATURE = "signature"
    TABLE = "table"
    UNKNOWN = "unknown"

    @classmethod
    def _missing_(cls, value: object) -> ExtendFieldType:
        logger.debug("extend_ai_unknown_field_type", raw=str(value))
        return cls.UNKNOWN


class ExtendBBox(BaseModel):
    """Extend bounding box: PDF points, top-left origin, 1 px == 1 pt."""

    model_config = ConfigDict(extra="allow")

    top: float
    left: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top


class ExtendFileMetadata(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    page_count: int | None = Field(default=None, alias="pageCount")


class ExtendFile(BaseModel):
    """An uploaded file handle."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str
    name: str | None = None
    type: str | None = None
    metadata: ExtendFileMetadata | None = None

    @property
    def page_count(self) -> int | None:
        return self.metadata.page_count if self.metadata else None


class ExtendTextEditOptions(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    combing: bool | None = None
    max_length: int | None = Field(default=None, alias="maxLength")


class ExtendDetectedField(BaseModel):
    """One ``extend_edit:*``-annotated property from the returned schema.

    ``name`` is not part of the payload — it is the property key, filled in by
    :func:`_parse_schema_properties`.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    name: str = ""
    field_type: ExtendFieldType = Field(
        default=ExtendFieldType.UNKNOWN, alias=FIELD_TYPE_KEY
    )
    page_index: int | None = Field(default=None, alias=PAGE_INDEX_KEY)
    bbox: ExtendBBox | None = Field(default=None, alias=BBOX_KEY)
    description: str | None = None
    text_edit_options: ExtendTextEditOptions | None = Field(
        default=None, alias=TEXT_EDIT_OPTIONS_KEY
    )
    # Tables: per-row heights as percentages of the table bbox height.
    row_heights: list[float] | None = Field(default=None, alias=ROW_HEIGHTS_KEY)
    # Table columns: percentage of the table bbox width (set on the column,
    # not on the table itself).
    column_width: float | None = Field(default=None, alias=COLUMN_WIDTH_KEY)
    # Radio/dropdown option values, when the engine returns them.
    enum_values: list[Any] | None = Field(default=None, alias="enum")
    max_items: int | None = Field(default=None, alias="maxItems")
    # Table column definitions, in ``items.properties`` insertion order.
    columns: list[ExtendDetectedField] = Field(default_factory=list)
    # Per-option boxes for radio groups, when present.
    options: list[ExtendDetectedField] = Field(default_factory=list)


class ExtendFormSchema(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    type: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class ExtendRunOutput(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    # ``schema_`` because ``schema`` shadows a pydantic BaseModel attribute.
    schema_: ExtendFormSchema | None = Field(default=None, alias="schema")
    annotated_schema: ExtendFormSchema | None = Field(
        default=None, alias="annotatedSchema"
    )
    mapping_result: Any = Field(default=None, alias="mappingResult")


SchemaSource = Literal["auto", "schema", "annotated"]

# Plausible carriers for per-option radio geometry. Undocumented, so we probe a
# few shapes and fall back to a single group-level checkbox (see the adapter).
_OPTION_LIST_KEYS = ("extend_edit:options", "extend_edit:enum_options", "options")


class FormDetectionRun(BaseModel):
    """A ``/detect_form`` response."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str | None = None
    object: str | None = None
    status: str | None = None
    failure_reason: str | None = Field(default=None, alias="failureReason")
    failure_message: str | None = Field(default=None, alias="failureMessage")
    file: ExtendFile | None = None
    config: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    output: ExtendRunOutput | None = None

    @property
    def page_count(self) -> int | None:
        if self.file and self.file.page_count:
            return self.file.page_count
        if self.metrics:
            raw = self.metrics.get("pageCount")
            if isinstance(raw, int):
                return raw
        return None

    def detected_fields(
        self, *, source: SchemaSource = "auto"
    ) -> list[ExtendDetectedField]:
        """Flatten the returned schema into top-level detected fields.

        ``auto`` prefers ``output.schema`` (the shape verified against live
        runs) and falls back to ``annotatedSchema`` when it carries properties
        and ``schema`` does not.
        """
        if self.output is None:
            return []

        primary = self.output.schema_
        annotated = self.output.annotated_schema
        if source == "schema":
            chosen = primary
        elif source == "annotated":
            chosen = annotated
        else:
            chosen = primary if (primary and primary.properties) else annotated

        if chosen is None or not chosen.properties:
            return []
        return _parse_schema_properties(chosen.properties)


def _parse_schema_properties(
    properties: dict[str, Any],
) -> list[ExtendDetectedField]:
    """Turn ``{name: property_dict}`` into ordered ``ExtendDetectedField``s."""
    fields: list[ExtendDetectedField] = []
    for name, raw in properties.items():
        if not isinstance(raw, dict):
            logger.debug("extend_ai_skipped_non_object_property", field=str(name))
            continue
        try:
            field = ExtendDetectedField.model_validate(raw)
        except Exception:
            logger.warning(
                "extend_ai_property_parse_failed", field=str(name), exc_info=True
            )
            continue
        field.name = str(name)
        field.columns = _parse_table_columns(raw)
        field.options = _parse_option_boxes(raw)
        fields.append(field)
    return fields


def _parse_table_columns(raw: dict[str, Any]) -> list[ExtendDetectedField]:
    """Extract a table's column definitions from ``items.properties``."""
    items = raw.get("items")
    if not isinstance(items, dict):
        return []
    props = items.get("properties")
    if not isinstance(props, dict):
        return []
    return _parse_schema_properties(props)


def _parse_option_boxes(raw: dict[str, Any]) -> list[ExtendDetectedField]:
    """Extract per-option boxes for a radio group, if the engine emits them."""
    for key in _OPTION_LIST_KEYS:
        candidate = raw.get(key)
        if not isinstance(candidate, list) or not candidate:
            continue
        parsed: list[ExtendDetectedField] = []
        for index, entry in enumerate(candidate):
            if not isinstance(entry, dict):
                continue
            try:
                option = ExtendDetectedField.model_validate(entry)
            except Exception:
                logger.warning("extend_ai_option_parse_failed", exc_info=True)
                continue
            label = entry.get("value") or entry.get("label") or entry.get("name")
            option.name = str(label) if label else str(index)
            parsed.append(option)
        if parsed:
            return parsed
    return []


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------


def is_configured() -> bool:
    """True when an Extend.ai API key is present in settings."""
    from src.settings import get_settings

    return bool(getattr(get_settings(), "EXTENDAI_API_KEY", None))


async def _sleep(seconds: float) -> None:
    """Indirection so tests can neutralise retry backoff."""
    await asyncio.sleep(seconds)


def _retry_delay(attempt: int, retry_after: float | None = None) -> float:
    """Exponential backoff with full jitter; a server Retry-After wins."""
    if retry_after is not None and retry_after > 0:
        return min(retry_after, RETRY_MAX_DELAY_SECONDS)
    ceiling = min(RETRY_BASE_DELAY_SECONDS * (2**attempt), RETRY_MAX_DELAY_SECONDS)
    return random.uniform(0, ceiling)


def _parse_retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        # HTTP-date form; we do not parse it, the backoff ceiling covers us.
        return None


def _request_id(response: httpx.Response) -> str | None:
    return response.headers.get("x-request-id") or response.headers.get("request-id")


class ExtendAiClient:
    """Thin async wrapper over Extend.ai's file + detect_form endpoints."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        api_version: str | None = None,
        engine_version: str | None = None,
        timeout_seconds: float | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        settings = None
        if (
            api_key is None
            or base_url is None
            or api_version is None
            or engine_version is None
            or timeout_seconds is None
        ):
            from src.settings import get_settings

            settings = get_settings()

        def _from_settings(name: str, fallback: Any) -> Any:
            if settings is None:
                return fallback
            return getattr(settings, name, None) or fallback

        self._api_key = (
            api_key if api_key is not None else _from_settings("EXTENDAI_API_KEY", None)
        )
        self._base_url = str(
            base_url
            if base_url is not None
            else _from_settings("EXTENDAI_BASE_URL", DEFAULT_EXTENDAI_BASE_URL)
        ).rstrip("/")
        self._api_version = str(
            api_version
            if api_version is not None
            else _from_settings("EXTENDAI_API_VERSION", DEFAULT_EXTENDAI_API_VERSION)
        )
        self._engine_version = str(
            engine_version
            if engine_version is not None
            else _from_settings(
                "EXTENDAI_ENGINE_VERSION", DEFAULT_EXTENDAI_ENGINE_VERSION
            )
        )
        self._timeout = float(
            timeout_seconds
            if timeout_seconds is not None
            else _from_settings(
                "EXTENDAI_TIMEOUT_SECONDS", DEFAULT_EXTENDAI_TIMEOUT_SECONDS
            )
        )
        self._http = http or httpx.AsyncClient(timeout=self._timeout)
        self._owns_http = http is None

    # -- lifecycle ---------------------------------------------------------

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> ExtendAiClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def is_configured(self) -> bool:
        """True when this client has an API key to authenticate with."""
        return bool(self._api_key)

    @property
    def engine_version(self) -> str:
        return self._engine_version

    # -- plumbing ----------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "x-extend-api-version": self._api_version,
            "Accept": "application/json",
        }

    def _require_key(self) -> None:
        if not self._api_key:
            raise ExtendAiAuthError("Extend.ai API key is not configured")

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        allow_404: bool = False,
    ) -> httpx.Response | None:
        """Send one request, retrying 429/5xx with backoff.

        Returns ``None`` only when ``allow_404`` is set and the server
        answered 404.
        """
        self._require_key()
        url = f"{self._base_url}{path}"
        last_error: ExtendAiError | None = None

        for attempt in range(MAX_RETRIES + 1):
            try:
                response = await self._http.request(
                    method,
                    url,
                    headers=self._headers(),
                    json=json,
                    files=files,
                )
            except httpx.HTTPError as exc:
                # Transport-level failure (timeout, connection reset): same
                # retry budget as a 5xx, since it is the same class of blip.
                last_error = ExtendAiError(f"Extend.ai request failed: {exc}")
                if attempt >= MAX_RETRIES:
                    raise last_error from exc
                await _sleep(_retry_delay(attempt))
                continue

            status = response.status_code
            request_id = _request_id(response)

            if status < 300:
                logger.info(
                    "extend_ai_request_ok",
                    method=method,
                    path=path,
                    status=status,
                    request_id=request_id,
                )
                return response

            if status == 404 and allow_404:
                return None

            if status in (401, 403):
                raise ExtendAiAuthError(
                    f"Extend.ai rejected the API key ({status})",
                    status_code=status,
                    request_id=request_id,
                )

            if status == 429:
                retry_after = _parse_retry_after(response)
                last_error = ExtendAiRateLimited(
                    "Extend.ai rate limit exceeded",
                    retry_after=retry_after,
                    status_code=status,
                    request_id=request_id,
                )
                if attempt >= MAX_RETRIES:
                    raise last_error
                logger.warning(
                    "extend_ai_rate_limited",
                    path=path,
                    attempt=attempt + 1,
                    retry_after=retry_after,
                    request_id=request_id,
                )
                await _sleep(_retry_delay(attempt, retry_after))
                continue

            if status >= 500:
                last_error = ExtendAiError(
                    f"Extend.ai server error ({status})",
                    status_code=status,
                    request_id=request_id,
                )
                if attempt >= MAX_RETRIES:
                    raise last_error
                logger.warning(
                    "extend_ai_server_error",
                    path=path,
                    status=status,
                    attempt=attempt + 1,
                    request_id=request_id,
                )
                await _sleep(_retry_delay(attempt))
                continue

            # Any other 4xx is a request-shape problem — retrying cannot help.
            raise ExtendAiError(
                f"Extend.ai request to {path} failed ({status}): "
                f"{_safe_error_body(response)}",
                status_code=status,
                request_id=request_id,
            )

        raise last_error or ExtendAiError(f"Extend.ai request to {path} failed")

    # -- endpoints ---------------------------------------------------------

    async def upload_pdf(self, pdf_bytes: bytes, filename: str) -> ExtendFile:
        """Upload a PDF and return its file handle."""
        response = await self._request(
            "POST",
            _UPLOAD_PATH,
            files={"file": (filename, pdf_bytes, "application/pdf")},
        )
        assert response is not None  # allow_404 not set
        file = ExtendFile.model_validate(response.json())
        logger.info(
            "extend_ai_file_uploaded",
            file_id=file.id,
            page_count=file.page_count,
        )
        return file

    async def detect_form(
        self,
        file_id: str,
        *,
        table_parsing: bool = True,
        radio_enums: bool = True,
        native_fields_only: bool = False,
    ) -> FormDetectionRun:
        """Run synchronous form detection over an already-uploaded file."""
        payload = {
            "file": {"id": file_id},
            "config": {
                "engineVersion": self._engine_version,
                "advancedOptions": {
                    "tableParsingEnabled": table_parsing,
                    "radioEnumsEnabled": radio_enums,
                    "nativeFieldsOnly": native_fields_only,
                    "conditionalGenerationEnabled": False,
                },
            },
        }
        response = await self._request("POST", _DETECT_FORM_PATH, json=payload)
        assert response is not None  # allow_404 not set
        run = FormDetectionRun.model_validate(response.json())

        if (run.status or "").upper() == "FAILED":
            logger.warning(
                "extend_ai_run_failed",
                run_id=run.id,
                failure_reason=run.failure_reason,
            )
            raise ExtendAiRunFailed(
                f"Extend.ai detection run failed: {run.failure_reason or 'unknown'}",
                run_id=run.id,
                failure_reason=run.failure_reason,
                failure_message=run.failure_message,
            )

        if (run.status or "").upper() != "PROCESSED":
            # The sync endpoint is documented to return only terminal runs, so
            # anything else means the contract moved. Surface it loudly rather
            # than letting an empty schema look like "no fields found".
            logger.warning(
                "extend_ai_run_not_processed",
                run_id=run.id,
                status=run.status,
            )

        logger.info(
            "extend_ai_detect_form_complete",
            run_id=run.id,
            status=run.status,
            engine_version=self._engine_version,
            metrics=run.metrics,
        )
        return run

    async def delete_file(self, file_id: str) -> None:
        """Best-effort delete for retention hygiene. Never raises."""
        try:
            await self._request("DELETE", f"{_FILES_PATH}/{file_id}", allow_404=True)
        except ExtendAiError:
            logger.warning("extend_ai_file_delete_failed", file_id=file_id)
            return
        logger.info("extend_ai_file_deleted", file_id=file_id)

    async def detect_form_from_bytes(
        self,
        pdf_bytes: bytes,
        filename: str,
        *,
        table_parsing: bool = True,
        radio_enums: bool = True,
        native_fields_only: bool = False,
    ) -> FormDetectionRun:
        """Upload, detect, then delete the upload — the usual entry point."""
        file = await self.upload_pdf(pdf_bytes, filename)
        try:
            return await self.detect_form(
                file.id,
                table_parsing=table_parsing,
                radio_enums=radio_enums,
                native_fields_only=native_fields_only,
            )
        finally:
            await self.delete_file(file.id)


def _safe_error_body(response: httpx.Response, limit: int = 300) -> str:
    """Short, non-throwing rendering of an error body for the message."""
    try:
        return response.text[:limit]
    except Exception:
        return "<unreadable body>"
