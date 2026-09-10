"""Unit tests for ``_with_attachment_urls`` in ``src.routes.chat``.

Background: a user-uploaded file reached the browser twice with two different
shapes. On the turn it was sent, the optimistic message still held the AI SDK's
base64 data URL, so an image rendered inline. After a refresh only the stored
row remained — ``filename``/``mediaType``/``s3_key`` and *no* ``url`` — and
``ChatMessage.tsx`` gates its preview on ``att.url &&
att.mediaType.startsWith("image/")``, so it fell through to a filename tile and
the preview silently disappeared. There is no download route for chat
attachments, so the URL has to be signed on read.

Covers:

* a key-only attachment gains a short-lived ``url``;
* an attachment that already carries a ``url`` (assistant-delivered) and one
  with no ``s3_key`` are both passed through untouched;
* the disposition split — an image is signed ``inline`` so an ``<img>`` can
  render it, markup and unknown types are signed ``attachment`` so stored
  markup is never executed in our origin;
* ``stored_mime`` wins over the client's ``mediaType`` claim;
* a failing signer degrades to ``url=None`` rather than 500ing the transcript;
* the input list is not mutated in place.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.routes.chat import _ATTACHMENT_URL_TTL_SECONDS, _with_attachment_urls


@pytest.fixture
def s3():
    """Patch the S3 service with a signer that echoes its inputs."""
    service = MagicMock()
    service.get_presigned_download_url.side_effect = lambda key, **kw: (
        f"https://signed.example/{key}"
    )
    with patch("src.routes.chat.get_s3_service", return_value=service):
        yield service


class TestWithAttachmentUrls:
    def test_empty_input_is_returned_as_is(self, s3):
        assert _with_attachment_urls(None) is None
        assert _with_attachment_urls([]) == []
        s3.get_presigned_download_url.assert_not_called()

    def test_key_only_attachment_gains_a_signed_url(self, s3):
        out = _with_attachment_urls(
            [{"filename": "rig.png", "mediaType": "image/png", "s3_key": "chat/1.png"}]
        )

        assert out is not None
        assert out[0]["url"] == "https://signed.example/chat/1.png"
        # The rest of the row is preserved — the chip renders from these.
        assert out[0]["filename"] == "rig.png"
        assert out[0]["mediaType"] == "image/png"

    def test_image_is_signed_inline_with_its_content_type(self, s3):
        _with_attachment_urls(
            [{"filename": "rig.png", "mediaType": "image/png", "s3_key": "chat/1.png"}]
        )

        _, kwargs = s3.get_presigned_download_url.call_args
        assert kwargs["disposition"] == "inline"
        assert kwargs["content_type"] == "image/png"
        assert kwargs["filename"] == "rig.png"
        assert kwargs["expiration"] == _ATTACHMENT_URL_TTL_SECONDS

    @pytest.mark.parametrize(
        "media_type",
        ["text/html", "image/svg+xml", None],
    )
    def test_markup_and_unknown_types_are_signed_as_attachments(self, s3, media_type):
        """Markup served inline from our origin is stored XSS.

        A blank type is treated the same way: the browser would fall back to
        whatever S3 recorded at upload and content-sniff what it doesn't know.
        """
        _with_attachment_urls(
            [{"filename": "x", "mediaType": media_type, "s3_key": "chat/x"}]
        )

        _, kwargs = s3.get_presigned_download_url.call_args
        assert kwargs["disposition"] == "attachment"

    def test_stored_mime_wins_over_the_clients_claim(self, s3):
        """``mediaType`` is what the browser asserted at upload time."""
        _with_attachment_urls(
            [
                {
                    "filename": "x.png",
                    "mediaType": "image/png",
                    "stored_mime": "text/html",
                    "s3_key": "chat/x",
                }
            ]
        )

        _, kwargs = s3.get_presigned_download_url.call_args
        assert kwargs["content_type"] == "text/html"
        assert kwargs["disposition"] == "attachment"

    def test_existing_url_is_left_untouched(self, s3):
        """Assistant-delivered attachments already carry their own URL."""
        out = _with_attachment_urls(
            [
                {
                    "filename": "report.pdf",
                    "mediaType": "application/pdf",
                    "s3_key": "chat/r.pdf",
                    "url": "https://already/there",
                }
            ]
        )

        assert out is not None
        assert out[0]["url"] == "https://already/there"
        s3.get_presigned_download_url.assert_not_called()

    def test_attachment_without_a_key_is_left_untouched(self, s3):
        out = _with_attachment_urls([{"filename": "x", "mediaType": "image/png"}])

        assert out is not None
        assert "url" not in out[0]
        s3.get_presigned_download_url.assert_not_called()

    def test_signing_failure_degrades_to_no_url(self, s3):
        """A transcript that renders without previews beats one that 500s."""
        s3.get_presigned_download_url.side_effect = RuntimeError("no creds")

        out = _with_attachment_urls(
            [{"filename": "x.png", "mediaType": "image/png", "s3_key": "chat/x"}]
        )

        assert out is not None
        assert out[0]["url"] is None
        assert out[0]["filename"] == "x.png"

    def test_stored_rows_are_not_mutated(self, s3):
        """The dicts belong to a live ``ChatMessage.attachments`` JSON column.

        Writing into them would mark the attribute dirty and let a later commit
        in the same session persist a URL that expires in 15 minutes.
        """
        stored = [
            {"filename": "x.png", "mediaType": "image/png", "s3_key": "chat/x"},
        ]

        out = _with_attachment_urls(stored)

        assert out is not None
        assert out[0]["url"] == "https://signed.example/chat/x"
        assert "url" not in stored[0]
