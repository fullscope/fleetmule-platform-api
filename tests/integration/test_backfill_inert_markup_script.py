"""Integration tests for scripts/backfill_inert_markup_objects.py.

The sweep closes the gap the rest of the HTML change left open: objects
uploaded *before* ``storage_headers`` existed still carry ``text/html`` on the
object itself.  Every endpoint that mints a URL for them now forces an
attachment disposition, so nothing is live — but that makes the guarantee
depend on every present and future call site remembering to ask, instead of on
the object being unrenderable in the first place.

Tests run against the moto S3 mock so the real boto3 calls (list, head, copy)
are exercised rather than asserted at call-args level.
"""

from scripts.backfill_inert_markup_objects import (
    find_markup_objects,
    needs_rewrite,
    rewrite_object,
)

_BUCKET = "fleetmule-test-bucket"


def _put(client, key: str, *, content_type: str, disposition: str | None = None):
    extra = {"ContentDisposition": disposition} if disposition else {}
    client.put_object(
        Bucket=_BUCKET,
        Key=key,
        Body=b"<html><body>MVR</body></html>",
        ContentType=content_type,
        **extra,
    )


class TestNeedsRewrite:
    """The predicate decides what the sweep touches — and what it leaves alone."""

    def test_markup_without_attachment_needs_rewrite(self):
        assert needs_rewrite("text/html", None) is True
        assert needs_rewrite("text/html", "inline") is True
        assert needs_rewrite("image/svg+xml", 'inline; filename="x.svg"') is True

    def test_markup_already_pinned_to_attachment_is_left_alone(self):
        """Already inert — rewriting would churn object versions for nothing."""
        assert needs_rewrite("text/html", "attachment") is False
        assert needs_rewrite("text/html", 'attachment; filename="mvr.html"') is False
        assert needs_rewrite("text/html", "ATTACHMENT") is False

    def test_non_markup_is_never_rewritten(self):
        assert needs_rewrite("application/pdf", "inline") is False
        assert needs_rewrite("image/png", None) is False
        # A blank type is unrenderable-by-default at the endpoints but is not
        # markup at rest; the sweep is not the place to guess at it.
        assert needs_rewrite(None, None) is False


class TestFindMarkupObjects:
    def test_finds_only_the_renderable_markup(self, mock_s3):
        _put(
            mock_s3,
            "clients/1/driver/2/MVR Report/legacy.html",
            content_type="text/html",
        )
        _put(
            mock_s3,
            "clients/1/driver/2/MVR Report/already-safe.html",
            content_type="text/plain; charset=utf-8",
            disposition="attachment",
        )
        _put(mock_s3, "clients/1/driver/2/CDL/cdl.pdf", content_type="application/pdf")
        _put(mock_s3, "clients/1/candidate/3/other/x.svg", content_type="image/svg+xml")

        found = find_markup_objects(mock_s3, _BUCKET, prefix="clients/")

        assert {obj.key for obj in found} == {
            "clients/1/driver/2/MVR Report/legacy.html",
            "clients/1/candidate/3/other/x.svg",
        }

    def test_prefix_scopes_the_scan(self, mock_s3):
        _put(mock_s3, "clients/1/a.html", content_type="text/html")
        _put(mock_s3, "clients/2/b.html", content_type="text/html")

        found = find_markup_objects(mock_s3, _BUCKET, prefix="clients/2/")

        assert [obj.key for obj in found] == ["clients/2/b.html"]

    def test_limit_stops_early(self, mock_s3):
        for i in range(5):
            _put(mock_s3, f"clients/1/{i}.html", content_type="text/html")

        found = find_markup_objects(mock_s3, _BUCKET, prefix="clients/", limit=2)

        assert len(found) == 2

    def test_empty_bucket_finds_nothing(self, mock_s3):
        assert find_markup_objects(mock_s3, _BUCKET, prefix="clients/") == []


class TestRewriteObject:
    def test_rewrite_makes_the_object_unrenderable_and_keeps_the_bytes(self, mock_s3):
        key = "clients/1/driver/2/MVR Report/legacy.html"
        _put(mock_s3, key, content_type="text/html")

        rewrite_object(mock_s3, _BUCKET, key)

        head = mock_s3.head_object(Bucket=_BUCKET, Key=key)
        assert head["ContentType"] == "text/plain; charset=utf-8"
        assert head["ContentDisposition"] == "attachment"
        # The markup itself is untouched — only the headers S3 serves it with
        # changed, so the document still downloads and still opens locally.
        body = mock_s3.get_object(Bucket=_BUCKET, Key=key)["Body"].read()
        assert body == b"<html><body>MVR</body></html>"

    def test_rewritten_object_is_no_longer_a_candidate(self, mock_s3):
        """The sweep is idempotent — a second run has nothing to do."""
        key = "clients/1/driver/2/MVR Report/legacy.html"
        _put(mock_s3, key, content_type="text/html")

        assert find_markup_objects(mock_s3, _BUCKET, prefix="clients/")
        rewrite_object(mock_s3, _BUCKET, key)
        assert find_markup_objects(mock_s3, _BUCKET, prefix="clients/") == []
