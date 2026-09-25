"""Unit tests for schema validators in client, user, and uc_message modules."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.schemas.client import HiringPipelineSettings, RequiredDocumentsSettings
from src.schemas.uc_message import (
    _SIGNATURE_FIELD_MAX_LEN,
    SENDER_CONTENT_ATTRIBUTES,
    MessageCreate,
    MessageRead,
)
from src.schemas.user import UserUpdate

# ---------------------------------------------------------------------------
# RequiredDocumentsSettings.deduplicate_and_strip validator
# ---------------------------------------------------------------------------


class TestRequiredDocumentsSettingsDeduplicate:
    def test_none_returns_none(self):
        s = RequiredDocumentsSettings(driver=None)
        assert s.driver is None

    def test_strips_whitespace(self):
        s = RequiredDocumentsSettings(driver=["  first_name  ", "last_name  "])
        assert s.driver == ["first_name", "last_name"]

    def test_deduplicates(self):
        s = RequiredDocumentsSettings(driver=["a", "b", "a", "c"])
        assert s.driver == ["a", "b", "c"]

    def test_removes_empty_strings(self):
        s = RequiredDocumentsSettings(driver=["a", "", "  ", "b"])
        assert s.driver == ["a", "b"]

    def test_preserves_order_after_dedup(self):
        s = RequiredDocumentsSettings(driver=["c", "a", "b", "a", "c"])
        assert s.driver == ["c", "a", "b"]

    def test_works_on_candidate_field(self):
        s = RequiredDocumentsSettings(candidate=["x", "x"])
        assert s.candidate == ["x"]

    def test_works_on_vehicle_field(self):
        s = RequiredDocumentsSettings(vehicle=["y ", " y"])
        assert s.vehicle == ["y"]

    def test_works_on_carrier_field(self):
        s = RequiredDocumentsSettings(carrier=["z"])
        assert s.carrier == ["z"]

    def test_all_fields_at_once(self):
        s = RequiredDocumentsSettings(
            candidate=["x", "x"],
            vehicle=["y ", " y"],
            carrier=["z"],
        )
        assert s.candidate == ["x"]
        assert s.vehicle == ["y"]
        assert s.carrier == ["z"]

    def test_empty_list_returns_empty_list(self):
        s = RequiredDocumentsSettings(driver=[])
        assert s.driver == []

    def test_all_whitespace_only_items_removed(self):
        s = RequiredDocumentsSettings(driver=["   ", "\t", "  "])
        assert s.driver == []


# ---------------------------------------------------------------------------
# HiringPipelineSettings.validate_steps validator
# ---------------------------------------------------------------------------


class TestHiringPipelineStepsValidator:
    def test_none_steps_ok(self):
        settings = HiringPipelineSettings(steps=None)
        assert settings.steps is None

    def test_valid_single_step(self):
        from fleetmule_core.schemas.pipeline import HiringPipelineStepConfig

        settings = HiringPipelineSettings(
            steps=[HiringPipelineStepConfig(id="cdl_review", position=0)]
        )
        assert len(settings.steps) == 1
        assert settings.steps[0].id == "cdl_review"

    def test_valid_multiple_steps(self):
        from fleetmule_core.schemas.pipeline import HiringPipelineStepConfig

        settings = HiringPipelineSettings(
            steps=[
                HiringPipelineStepConfig(id="cdl_review", position=0),
                HiringPipelineStepConfig(id="mvr", position=1),
                HiringPipelineStepConfig(id="drug_test", position=2),
            ]
        )
        assert len(settings.steps) == 3

    def test_unknown_step_id_raises(self):
        from fleetmule_core.schemas.pipeline import HiringPipelineStepConfig

        with pytest.raises(ValidationError, match="Unknown pipeline step"):
            HiringPipelineSettings(
                steps=[HiringPipelineStepConfig(id="bogus_step", position=1)]
            )

    def test_duplicate_step_ids_raises(self):
        from fleetmule_core.schemas.pipeline import HiringPipelineStepConfig

        with pytest.raises(ValidationError, match="Duplicate step"):
            HiringPipelineSettings(
                steps=[
                    HiringPipelineStepConfig(id="cdl_review", position=0),
                    HiringPipelineStepConfig(id="cdl_review", position=1),
                ]
            )

    def test_duplicate_positions_raises(self):
        from fleetmule_core.schemas.pipeline import HiringPipelineStepConfig

        with pytest.raises(ValidationError, match="Duplicate step"):
            HiringPipelineSettings(
                steps=[
                    HiringPipelineStepConfig(id="cdl_review", position=0),
                    HiringPipelineStepConfig(id="mvr", position=0),
                ]
            )

    def test_enforce_order_defaults_to_true(self):
        settings = HiringPipelineSettings(steps=None)
        assert settings.enforce_order is True

    def test_enforce_order_can_be_set_false(self):
        settings = HiringPipelineSettings(steps=None, enforce_order=False)
        assert settings.enforce_order is False


# ---------------------------------------------------------------------------
# UserUpdate.normalize_whatsapp_phone validator
# ---------------------------------------------------------------------------


class TestUserUpdateWhatsappValidator:
    def test_none_returns_none(self):
        u = UserUpdate(whatsapp_phone=None)
        assert u.whatsapp_phone is None

    def test_valid_e164_number(self):
        u = UserUpdate(whatsapp_phone="+12025551234")
        assert u.whatsapp_phone == "+12025551234"

    def test_invalid_phone_raises(self):
        with pytest.raises(ValidationError):
            UserUpdate(whatsapp_phone="not-a-phone")

    def test_normalizes_digits_only_to_e164(self):
        # digits-only (no leading +) is accepted and canonicalized
        u = UserUpdate(whatsapp_phone="12025551234")
        assert u.whatsapp_phone == "+12025551234"

    def test_strips_separators_and_normalizes(self):
        u = UserUpdate(whatsapp_phone="+1-202-555-1234")
        assert u.whatsapp_phone == "+12025551234"

    def test_empty_string_raises(self):
        with pytest.raises(ValidationError):
            UserUpdate(whatsapp_phone="")

    def test_too_short_number_raises(self):
        # fewer than 8 digits — outside E.164 range
        with pytest.raises(ValidationError):
            UserUpdate(whatsapp_phone="+1234567")

    def test_unrelated_fields_unaffected(self):
        u = UserUpdate(email="test@example.com", whatsapp_phone=None)
        assert u.email == "test@example.com"
        assert u.whatsapp_phone is None


# ---------------------------------------------------------------------------
# MessageRead._populate_unified_fields model_validator
# ---------------------------------------------------------------------------


def _make_msg(**overrides):
    defaults = {
        "id": 1,
        "carrier_id": 1,
        "conversation_id": 1,
        "inbox_id": 1,
        "sender_id": 1,
        "contact_id": 1,
        "message_type": "outgoing",
        "content": "hello",
        "content_type": "text",
        "channel_type": "email",
        "content_attributes": {},
        "status": "sent",
        "source_id": None,
        "private": False,
        "created_at": datetime.now(UTC),
        "updated_at": None,
    }
    defaults.update(overrides)
    return MessageRead(**defaults)


class TestMessageReadUnifiedFields:
    def test_subject_from_content_attributes(self):
        msg = _make_msg(content_attributes={"subject": "RE: stuff"})
        assert msg.subject == "RE: stuff"

    def test_subject_not_overwritten_if_already_set(self):
        msg = _make_msg(
            subject="explicit", content_attributes={"subject": "from attrs"}
        )
        assert msg.subject == "explicit"

    def test_body_from_body_html(self):
        msg = _make_msg(content_attributes={"body_html": "<p>html</p>"})
        assert msg.body == "<p>html</p>"

    def test_body_falls_back_to_content(self):
        msg = _make_msg(content="plain text", content_attributes={})
        assert msg.body == "plain text"

    def test_body_not_overwritten_if_already_set(self):
        msg = _make_msg(body="explicit body", content_attributes={"body_html": "nope"})
        assert msg.body == "explicit body"

    def test_subject_none_when_not_in_attrs(self):
        msg = _make_msg(content_attributes={})
        assert msg.subject is None

    def test_body_html_takes_priority_over_content(self):
        msg = _make_msg(
            content="text fallback", content_attributes={"body_html": "<b>rich</b>"}
        )
        assert msg.body == "<b>rich</b>"

    def test_content_none_body_falls_back_to_none(self):
        msg = _make_msg(content=None, content_attributes={})
        assert msg.body is None


# ---------------------------------------------------------------------------
# MessageCreate._cap_signature_fields validator
# ---------------------------------------------------------------------------


class TestMessageCreateSenderSuppliedFields:
    """What a sender may write onto the message it sends. Everything else on a
    message's attributes is the platform's, and fetched on the platform's word."""

    def test_the_web_apps_reply_is_accepted(self):
        msg = MessageCreate(
            content="Thanks",
            content_type="text",
            message_type="outgoing",
            content_attributes={
                "reply_to_message": {
                    "message_id": "42",
                    "sender_name": "A",
                    "text": "hi",
                },
                "in_reply_to": "<abc@mail>",
            },
        )
        assert set(msg.content_attributes) == {"reply_to_message", "in_reply_to"}

    def test_every_allowed_key_is_accepted(self):
        attrs = {
            "reply_to_message": {"message_id": 1},
            "in_reply_to": "<id>",
            "subject": "Re: CDL",
            "body_html": "<p>Hello</p>",
        }
        assert set(attrs) == set(SENDER_CONTENT_ATTRIBUTES)
        assert MessageCreate(content_attributes=attrs).content_attributes == attrs

    def test_no_attributes_is_fine(self):
        assert MessageCreate().content_attributes is None
        assert MessageCreate(content_attributes={}).content_attributes == {}

    @pytest.mark.parametrize(
        "attrs",
        [
            # The email attachment proxy downloads an s3_key or cached URL.
            {"attachments": [{"attachment_id": "x", "s3_key": "clients/9/doc.pdf"}]},
            # The recording proxy sends provider credentials to this URL.
            {"data": {"call_recording_url": "https://attacker.example/rec"}},
            {"telegram_file_id": "AwAC"},
            {"voice_transcription": {"status": "transcribed"}},
            {"subject": "ok", "agentmail_message_id": "m1"},
        ],
    )
    def test_a_platform_owned_attribute_is_refused(self, attrs):
        with pytest.raises(ValidationError) as exc:
            MessageCreate(content_attributes=attrs)
        # The refusal names what is accepted, so a caller can correct it.
        assert "reply_to_message" in str(exc.value)

    @pytest.mark.parametrize(
        "attrs",
        [{"subject": 5}, {"reply_to_message": "42"}, {"body_html": ["<p>"]}],
    )
    def test_an_allowed_key_of_the_wrong_type_is_refused(self, attrs):
        with pytest.raises(ValidationError):
            MessageCreate(content_attributes=attrs)

    @pytest.mark.parametrize("message_type", ["incoming", "activity"])
    def test_only_an_outgoing_message_can_be_sent(self, message_type):
        with pytest.raises(ValidationError):
            MessageCreate(message_type=message_type)

    @pytest.mark.parametrize("content_type", ["voice_call", "audio", "image", "file"])
    def test_only_text_can_be_sent_here(self, content_type):
        with pytest.raises(ValidationError):
            MessageCreate(content_type=content_type)


class TestMessageCreateSignatureFields:
    def test_sender_name_stripped(self):
        msg = MessageCreate(sender_name="  Alice  ")
        assert msg.sender_name == "Alice"

    def test_sender_role_stripped(self):
        msg = MessageCreate(sender_role="  Recruiter  ")
        assert msg.sender_role == "Recruiter"

    def test_none_passes_through(self):
        msg = MessageCreate(sender_name=None, sender_role=None)
        assert msg.sender_name is None
        assert msg.sender_role is None

    def test_long_sender_name_truncated_not_rejected(self):
        msg = MessageCreate(sender_name="x" * (_SIGNATURE_FIELD_MAX_LEN + 100))
        assert len(msg.sender_name) == _SIGNATURE_FIELD_MAX_LEN

    def test_long_sender_role_truncated_not_rejected(self):
        msg = MessageCreate(sender_role="y" * (_SIGNATURE_FIELD_MAX_LEN + 100))
        assert len(msg.sender_role) == _SIGNATURE_FIELD_MAX_LEN

    def test_whitespace_only_becomes_empty(self):
        msg = MessageCreate(sender_name="    ")
        assert msg.sender_name == ""
