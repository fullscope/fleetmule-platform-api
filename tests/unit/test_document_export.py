"""Unit tests for the document export service: categories, paths, zip, slot."""

from __future__ import annotations

import csv
import io
import json
import threading
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from fleetmule_core.models.document import EntityType

from src.services import document_export as export
from src.services.document_export import ExportCategory, ExportItem
from src.workers.tasks.document_export import sweep_exports
from tests.fakes import FakeRedis


def _item(category=ExportCategory.dq, **kw) -> ExportItem:
    defaults = {
        "category": category,
        "s3_key": "k",
        "filename": "file.pdf",
        "entity_label": "Jo Doe (#1)",
        "document_type": "CDL Front",
    }
    defaults.update(kw)
    return ExportItem(**defaults)


def _ago(seconds: float) -> str:
    return (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat()


def _index_rows(zf: zipfile.ZipFile) -> list[list[str]]:
    return list(csv.reader(io.StringIO(zf.read("index.csv").decode("utf-8-sig"))))


class TestCategories:
    def test_every_entity_type_has_a_category(self):
        """A type missing from the map drops its files from "everything"."""
        assert set(export.ENTITY_TYPE_CATEGORY) == set(EntityType)

    def test_every_category_has_a_folder(self):
        assert set(export.CATEGORY_FOLDERS) == set(ExportCategory)

    def test_a_category_outside_the_documents_store_needs_its_own_permission(self):
        """documents.view covers EntityDocument alone; every other store's files
        are only as visible as that store's own routes make them."""
        from_documents = set(export.ENTITY_TYPE_CATEGORY.values())
        others = set(ExportCategory) - from_documents
        assert others == {
            ExportCategory.dispute,
            ExportCategory.incident,
            ExportCategory.esign,
        }
        assert set(export.CATEGORY_EXTRA_PERMISSION) == others

    def test_inspection_uploads_are_inspection_files(self):
        """The inspections page files uploads as entity_type=inspection."""
        assert (
            export.ENTITY_TYPE_CATEGORY[EntityType.inspection]
            is ExportCategory.inspection
        )


class TestAssignPaths:
    def test_path_is_category_entity_type_filename(self):
        item = _item()
        export.assign_paths([item])
        assert item.path == "DQ files/Jo Doe (#1)/CDL Front/file.pdf"

    def test_company_files_have_no_entity_folder(self):
        item = _item(ExportCategory.company, entity_label=None)
        export.assign_paths([item])
        assert item.path == "Company files/CDL Front/file.pdf"

    def test_duplicates_are_suffixed_case_insensitively(self):
        items = [_item(filename="CDL.pdf"), _item(filename="cdl.pdf"), _item()]
        items.append(_item(filename="CDL.pdf"))
        export.assign_paths(items)
        paths = [i.path.rsplit("/", 1)[1] for i in items]
        assert paths == ["CDL.pdf", "cdl (2).pdf", "file.pdf", "CDL (3).pdf"]
        assert len({i.path.lower() for i in items}) == len(items)

    def test_slash_in_a_label_stays_part_of_the_name(self):
        item = _item(ExportCategory.vehicle, entity_label="Unit 12/B (#4)")
        export.assign_paths([item])
        assert item.path.split("/")[1] == "Unit 12-B (#4)"

    @pytest.mark.parametrize(
        "filename,label,doc_type",
        [
            ("../../etc/passwd", "Jo", "CDL"),
            ("file.pdf", "..", ".."),
            ("C:\\evil\\x.pdf", "../..", "a/../../b"),
        ],
    )
    def test_nothing_escapes_the_category_folder(self, filename, label, doc_type):
        item = _item(filename=filename, entity_label=label, document_type=doc_type)
        export.assign_paths([item])
        parts = item.path.split("/")
        assert parts[0] == "DQ files"
        assert len(parts) == 4
        assert all(p and p not in (".", "..") for p in parts)

    def test_long_names_are_capped_and_keep_their_extension(self):
        item = _item(filename="x" * 300 + ".pdf", entity_label="J" * 300)
        export.assign_paths([item])
        parts = item.path.split("/")
        assert all(len(p) <= 60 for p in parts)
        assert parts[-1].endswith(".pdf")
        assert len(item.path) < 260

    @pytest.mark.parametrize("name", ["CON", "nul", "Com1", "LPT9"])
    def test_names_windows_reserves_are_renamed(self, name):
        item = _item(filename=f"{name}.pdf", document_type=name)
        export.assign_paths([item])
        _, _, doc_type, filename = item.path.split("/")
        assert doc_type == f"_{name}"
        assert filename == f"_{name}.pdf"

    def test_a_name_merely_starting_like_a_reserved_one_is_kept(self):
        item = _item(filename="CONTRACT.pdf", document_type="Console")
        export.assign_paths([item])
        assert item.path.endswith("/Console/CONTRACT.pdf")


class TestZipFilename:
    def test_is_ascii(self):
        created = datetime(2026, 9, 28, tzinfo=UTC)
        name = export.zip_filename("Transportes Añil / Ñu", created)
        assert name.isascii()
        assert name == "Transportes Anil - Nu documents 2026-09-28.zip"

    def test_a_name_with_nothing_ascii_falls_back(self):
        created = datetime(2026, 9, 28, tzinfo=UTC)
        assert (
            export.zip_filename("日本", created) == "carrier documents 2026-09-28.zip"
        )


class TestAbandonment:
    def test_a_long_run_that_queued_first_is_not_abandoned(self):
        job = {
            "status": "running",
            "created_at": _ago(export.ACTIVE_TTL_SECONDS + 600),
            "started_at": _ago(60),
        }
        assert not export.is_abandoned(job)
        assert export.as_reported(job)["status"] == "running"

    @pytest.mark.parametrize(
        "status,field", [("queued", "created_at"), ("running", "started_at")]
    )
    def test_past_the_slot_lifetime_it_reads_as_failed(self, status, field):
        job = {
            "status": status,
            "created_at": _ago(10),
            field: _ago(export.ACTIVE_TTL_SECONDS + 1),
        }
        reported = export.as_reported(job)
        assert reported["status"] == "failed"
        assert reported["error"] == export.ABANDONED
        assert job["status"] == status  # the stored record is not rewritten

    def test_finished_jobs_are_never_abandoned(self):
        job = {"status": "succeeded", "created_at": _ago(10**6)}
        assert export.as_reported(job) is job


class _Body:
    def __init__(self, data: bytes):
        self.data = data
        self.closed = False

    def close(self):
        self.closed = True

    def iter_chunks(self, size):
        for i in range(0, len(self.data), size):
            yield self.data[i : i + size]


class _FakeS3:
    """get_object over a dict; a missing key raises the shape S3 sends."""

    def __init__(self, objects, error_code="NoSuchKey", delays=None):
        self.objects = objects
        self.error_code = error_code
        self.delays = delays or {}
        self.in_flight = 0
        self.peak = 0
        self.bodies: list[_Body] = []
        self._lock = threading.Lock()

    def get_object(self, Bucket, Key):  # noqa: N803 — boto3's own spelling
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            time.sleep(self.delays.get(Key, 0))
            if Key not in self.objects:
                raise ClientError(
                    {"Error": {"Code": self.error_code, "Message": "x"}}, "GetObject"
                )
            body = _Body(self.objects[Key])
            self.bodies.append(body)
            return {"Body": body}
        finally:
            with self._lock:
                self.in_flight -= 1


class TestBuildZip:
    def _build(self, items, s3, **kw):
        export.assign_paths(items)
        out = io.BytesIO()
        result = export.build_zip(items, s3, "bucket", out, **kw)
        out.seek(0)
        return result, zipfile.ZipFile(out)

    def test_files_land_at_their_paths_and_index_lists_them(self):
        items = [
            _item(
                s3_key="a",
                status="Pending review",
                issue_date=date(2026, 1, 2),
                expiry_date=date(2028, 1, 2),
                uploaded_at=datetime(2026, 9, 1, 14, 5, tzinfo=UTC),
            ),
            _item(ExportCategory.dispute, s3_key="b"),
        ]
        result, zf = self._build(items, _FakeS3({"a": b"AAA", "b": b"BB"}))

        assert result.included == 2
        assert result.size_bytes == 5
        assert zf.read(items[0].path) == b"AAA"
        assert zf.read(items[1].path) == b"BB"
        header, first, second = _index_rows(zf)
        assert header[0] == "Path"
        assert first == [
            items[0].path,
            "DQ files",
            "Jo Doe (#1)",
            "CDL Front",
            "Pending review",
            "2026-01-02",
            "2028-01-02",
            "2026-09-01 14:05",
            "Yes",
        ]
        assert second[0] == items[1].path

    def test_entries_keep_their_order_while_fetches_overlap(self):
        """Fetched ahead, written in order: the slowest file first must still
        come first, and more than one fetch must actually be in flight."""
        keys = [f"k{i}" for i in range(12)]
        items = [_item(s3_key=k, filename=f"{k}.pdf") for k in keys]
        s3 = _FakeS3(
            {k: k.encode() for k in keys},
            delays={k: 0.05 * (12 - i) / 12 for i, k in enumerate(keys)},
        )
        _, zf = self._build(items, s3)

        assert zf.namelist()[:-1] == [i.path for i in items]
        assert [zf.read(i.path) for i in items] == [k.encode() for k in keys]
        assert s3.peak > 1
        # Every response is closed, so its connection goes back to the pool.
        assert len(s3.bodies) == len(keys)
        assert all(b.closed for b in s3.bodies)

    def test_a_file_missing_from_storage_is_listed_not_fatal(self):
        items = [_item(s3_key="gone"), _item(s3_key="a", filename="b.pdf")]
        result, zf = self._build(items, _FakeS3({"a": b"A"}))

        assert result.included == 1
        assert result.missing == [items[0]]
        assert items[0].path not in zf.namelist()
        included = {r[0]: r[-1] for r in _index_rows(zf)[1:]}
        assert included[items[0].path] == "No - file missing from storage"
        assert included[items[1].path] == "Yes"

    def test_index_cells_cannot_run_as_formulas(self):
        items = [
            _item(s3_key="a", document_type='=HYPERLINK("http://x")'),
            _item(s3_key="b", filename="@SUM(1).pdf", entity_label="+Jo (#2)"),
        ]
        _, zf = self._build(items, _FakeS3({"a": b"A", "b": b"B"}))
        cells = [c for row in _index_rows(zf)[1:] for c in row]
        assert not any(c[:1] in "=+-@" for c in cells if c)
        assert '\'=HYPERLINK("http://x")' in cells

    def test_any_other_storage_error_fails_the_export(self):
        items = [_item(s3_key="a")]
        with pytest.raises(ClientError):
            self._build(items, _FakeS3({}, error_code="AccessDenied"))

    def test_the_error_that_stopped_it_is_the_one_raised(self, monkeypatch):
        """Stopping cancels the fetches still queued, and cleaning those up must
        not replace the storage error with a CancelledError."""
        from concurrent.futures import ThreadPoolExecutor

        # One thread under an eight-deep window leaves seven fetches queued.
        monkeypatch.setattr(
            export, "ThreadPoolExecutor", lambda max_workers: ThreadPoolExecutor(1)
        )
        keys = [f"k{i}" for i in range(8)]
        items = [_item(s3_key=k, filename=f"{k}.pdf") for k in keys]
        s3 = _FakeS3(
            dict.fromkeys(keys[1:], b"x"),
            error_code="AccessDenied",
            delays=dict.fromkeys(keys[1:], 0.05),
        )
        with pytest.raises(ClientError, match="AccessDenied"):
            self._build(items, s3)

    def test_the_ceiling_counts_the_whole_archive_not_one_file(self):
        items = [_item(s3_key="a", filename="1.pdf"), _item(s3_key="b")]
        s3 = _FakeS3({"a": b"x" * 6, "b": b"y" * 6})
        with pytest.raises(export.ExportTooLargeError):
            self._build(items, s3, max_bytes=10)


class TestSlot:
    async def test_a_second_export_anywhere_is_refused_and_told_whose(self):
        redis = FakeRedis()
        await export.save_job(redis, {"export_id": "e1", "client_id": 7})
        await export.claim_slot(redis, "e1")
        assert redis.ttls[export.ACTIVE_KEY] == export.ACTIVE_TTL_SECONDS

        with pytest.raises(export.ExportBusyError) as busy:
            await export.claim_slot(redis, "e2")
        assert busy.value.holder == {"export_id": "e1", "client_id": 7}

    async def test_a_holder_whose_record_is_gone_is_still_busy(self):
        """No takeover: the TTL frees the slot, not a reader guessing."""
        redis = FakeRedis()
        redis.kv[export.ACTIVE_KEY] = "vanished"
        with pytest.raises(export.ExportBusyError) as busy:
            await export.claim_slot(redis, "e2")
        assert busy.value.holder is None

    async def test_release_frees_only_its_own_slot(self):
        redis = FakeRedis()
        await export.claim_slot(redis, "e2")
        await export.release_slot(redis, "e1")
        assert redis.kv[export.ACTIVE_KEY] == "e2"
        await export.release_slot(redis, "e2")
        assert export.ACTIVE_KEY not in redis.kv

    async def test_renewing_restarts_the_slot_lifetime(self):
        redis = FakeRedis()
        await export.claim_slot(redis, "e1")
        redis.ttls[export.ACTIVE_KEY] = 5
        await export.renew_slot(redis)
        assert redis.ttls[export.ACTIVE_KEY] == export.ACTIVE_TTL_SECONDS

    async def test_job_expires_with_the_zip(self):
        redis = FakeRedis()
        await export.save_job(redis, {"export_id": "e1", "status": "queued"})
        key = export.JOB_KEY.format(export_id="e1")
        assert redis.ttls[key] == export.RETENTION_SECONDS
        assert json.loads(redis.kv[key])["status"] == "queued"


class TestSweep:
    def test_deletes_old_zips_and_nothing_outside_the_prefix(
        self, mock_s3, monkeypatch
    ):
        bucket = mock_s3.list_buckets()["Buckets"][0]["Name"]
        mock_s3.put_object(Bucket=bucket, Key="document-exports/1/a.zip", Body=b"z")
        mock_s3.put_object(Bucket=bucket, Key="clients/1/doc.pdf", Body=b"d")

        # Inside the retention window nothing goes.
        assert sweep_exports(mock_s3, bucket) == 0

        monkeypatch.setattr(export, "RETENTION_SECONDS", -60)
        assert sweep_exports(mock_s3, bucket) == 1
        keys = [o["Key"] for o in mock_s3.list_objects_v2(Bucket=bucket)["Contents"]]
        assert keys == ["clients/1/doc.pdf"]

    def test_empty_bucket_is_a_no_op(self):
        s3 = MagicMock()
        s3.get_paginator.return_value.paginate.return_value = [{}]
        assert sweep_exports(s3, "b") == 0
        s3.delete_objects.assert_not_called()
