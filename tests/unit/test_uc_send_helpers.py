"""Tests for pure helper functions in UnifiedChat send services + overlay AI.

Covers untested pure functions:
- email/send.py: _resolve_content_type (MIME to ContentType)
- telegram/send.py: _resolve_telegram_method, _resolve_media_group_type
- overlay_ai_service.py: _extract_field_hints (fields_definition to hint text)

No database, no async, no external deps -- pure function assertions only.
"""

from src.services.overlay_ai_service import _extract_field_hints
from src.services.unifiedchat_service.email.send import _resolve_content_type
from src.services.unifiedchat_service.telegram.send import (
    _resolve_media_group_type,
    _resolve_telegram_method,
)

# ---------------------------------------------------------------------------
# _resolve_content_type
# ---------------------------------------------------------------------------


class TestResolveContentType:
    """MIME type to ContentType mapping for email attachments."""

    def test_image_jpeg(self):
        assert _resolve_content_type("image/jpeg") == "image"

    def test_image_png(self):
        assert _resolve_content_type("image/png") == "image"

    def test_image_gif(self):
        assert _resolve_content_type("image/gif") == "image"

    def test_audio_mpeg(self):
        assert _resolve_content_type("audio/mpeg") == "audio"

    def test_audio_ogg(self):
        assert _resolve_content_type("audio/ogg") == "audio"

    def test_video_mp4(self):
        assert _resolve_content_type("video/mp4") == "video"

    def test_video_quicktime(self):
        assert _resolve_content_type("video/quicktime") == "video"

    def test_application_pdf_fallback(self):
        assert _resolve_content_type("application/pdf") == "file"

    def test_text_plain_fallback(self):
        assert _resolve_content_type("text/plain") == "file"

    def test_application_zip_fallback(self):
        assert _resolve_content_type("application/zip") == "file"


# ---------------------------------------------------------------------------
# _resolve_telegram_method
# ---------------------------------------------------------------------------


class TestResolveTelegramMethod:
    """MIME to (content_type, tg_method, tg_field) for Telegram sends."""

    def test_image_returns_send_photo(self):
        ct, method, field = _resolve_telegram_method("image/jpeg")
        assert ct == "image"
        assert method == "sendPhoto"
        assert field == "photo"

    def test_image_png_same(self):
        ct, method, field = _resolve_telegram_method("image/png")
        assert ct == "image"
        assert method == "sendPhoto"
        assert field == "photo"

    def test_audio_returns_send_audio(self):
        ct, method, field = _resolve_telegram_method("audio/mpeg")
        assert ct == "audio"
        assert method == "sendAudio"
        assert field == "audio"

    def test_video_returns_send_video(self):
        ct, method, field = _resolve_telegram_method("video/mp4")
        assert ct == "video"
        assert method == "sendVideo"
        assert field == "video"

    def test_pdf_fallback_send_document(self):
        ct, method, field = _resolve_telegram_method("application/pdf")
        assert ct == "file"
        assert method == "sendDocument"
        assert field == "document"

    def test_text_fallback_send_document(self):
        ct, method, field = _resolve_telegram_method("text/csv")
        assert ct == "file"
        assert method == "sendDocument"
        assert field == "document"

    def test_unknown_mime_fallback(self):
        ct, method, field = _resolve_telegram_method("application/octet-stream")
        assert ct == "file"
        assert method == "sendDocument"
        assert field == "document"


# ---------------------------------------------------------------------------
# _resolve_media_group_type
# ---------------------------------------------------------------------------


class TestResolveMediaGroupType:
    """MIME to InputMedia type for Telegram sendMediaGroup."""

    def test_image(self):
        assert _resolve_media_group_type("image/jpeg") == "photo"

    def test_image_png(self):
        assert _resolve_media_group_type("image/png") == "photo"

    def test_audio(self):
        assert _resolve_media_group_type("audio/ogg") == "audio"

    def test_video(self):
        assert _resolve_media_group_type("video/mp4") == "video"

    def test_pdf_fallback(self):
        assert _resolve_media_group_type("application/pdf") == "document"

    def test_unknown_fallback(self):
        assert _resolve_media_group_type("application/x-custom") == "document"


# ---------------------------------------------------------------------------
# _extract_field_hints
# ---------------------------------------------------------------------------


class TestExtractFieldHints:
    """Fields definition dict to readable hint string for overlay AI."""

    def test_structured_sections(self):
        defn = {
            "sections": [
                {
                    "fields": [
                        {"id": "full_name", "label": "Full Name", "type": "text"},
                        {"id": "dob", "label": "Date of Birth", "type": "date"},
                    ]
                }
            ]
        }
        result = _extract_field_hints(defn)
        assert "full_name (text): Full Name" in result
        assert "dob (date): Date of Birth" in result

    def test_flat_fields_list(self):
        defn = {
            "fields": [
                {"id": "email", "label": "Email Address", "type": "email"},
                {"id": "phone", "label": "Phone"},
            ]
        }
        result = _extract_field_hints(defn)
        assert "email (email): Email Address" in result
        # Default type is "text"
        assert "phone (text): Phone" in result

    def test_signer_roles(self):
        defn = {
            "signer_roles": [
                {"role": "driver", "label": "Driver"},
                {"role": "manager", "label": "Manager"},
            ]
        }
        result = _extract_field_hints(defn)
        assert "driver_signature (signature): Driver signature" in result
        assert "manager_signature (signature): Manager signature" in result

    def test_mixed_sections_and_roles(self):
        defn = {
            "sections": [{"fields": [{"id": "name", "label": "Name", "type": "text"}]}],
            "signer_roles": [{"role": "employee", "label": "Employee"}],
        }
        result = _extract_field_hints(defn)
        assert "name (text): Name" in result
        assert "employee_signature (signature): Employee signature" in result

    def test_empty_definition_returns_json(self):
        """Empty dict falls back to JSON dump."""
        result = _extract_field_hints({})
        assert result == "{}"

    def test_field_without_id_skipped(self):
        defn = {
            "sections": [
                {"fields": [{"label": "No ID Field"}, {"id": "valid", "label": "OK"}]}
            ]
        }
        result = _extract_field_hints(defn)
        assert "No ID Field" not in result
        assert "valid" in result

    def test_empty_sections_falls_back_to_json(self):
        defn = {"sections": [{"fields": []}]}
        result = _extract_field_hints(defn)
        # No fields with IDs → falls back to JSON dump
        assert "sections" in result

    def test_role_without_role_id_skipped(self):
        defn = {
            "signer_roles": [
                {"label": "No Role ID"},
                {"role": "admin", "label": "Admin"},
            ]
        }
        result = _extract_field_hints(defn)
        assert "No Role ID" not in result
        assert "admin_signature" in result

    def test_flat_fields_with_non_dict_entries(self):
        """Non-dict entries in flat fields list are skipped."""
        defn = {"fields": ["string_entry", {"id": "real", "label": "Real"}]}
        result = _extract_field_hints(defn)
        assert "real (text): Real" in result

    def test_default_type_is_text(self):
        defn = {"fields": [{"id": "notes", "label": "Notes"}]}
        result = _extract_field_hints(defn)
        assert "notes (text): Notes" in result
