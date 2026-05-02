"""
Unit tests for schema validators in admin.py, scheduled_task.py, and uc_contact.py.
Closes coverage gaps on normalize_whatsapp_phone, sanitize_error_message, and
validate_contact_type_id validators.
"""

import pytest
from pydantic import ValidationError

from src.schemas.admin import UserAdminUpdate
from src.schemas.scheduled_task import ScheduledTaskRunRead
from src.schemas.uc_contact import ContactCreate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TASK_RUN_BASE = {
    "id": 1,
    "scheduled_task_id": 1,
    "client_id": 1,
    "status": "success",
    "started_at": None,
    "finished_at": None,
    "duration_ms": None,
    "output_text": None,
    "output_data": None,
    "input_tokens": None,
    "output_tokens": None,
    "delivered_channels": None,
    "triggered_by": "scheduler",
    "created_at": None,
}

# ---------------------------------------------------------------------------
# Module 1: src/schemas/admin.py — UserAdminUpdate.normalize_whatsapp_phone
# ---------------------------------------------------------------------------


class TestUserAdminUpdateWhatsappValidator:
    def test_none_returns_none(self):
        u = UserAdminUpdate(whatsapp_phone=None)
        assert u.whatsapp_phone is None

    def test_valid_e164_number(self):
        u = UserAdminUpdate(whatsapp_phone="+12025551234")
        assert u.whatsapp_phone == "+12025551234"

    def test_invalid_phone_raises(self):
        with pytest.raises(ValidationError):
            UserAdminUpdate(whatsapp_phone="not-a-phone")


# ---------------------------------------------------------------------------
# Module 2: src/schemas/scheduled_task.py — ScheduledTaskRunRead.sanitize_error_message
# ---------------------------------------------------------------------------


class TestScheduledTaskRunReadSanitizeErrorMessage:
    def test_error_message_sanitized_from_dict(self):
        data = {**_TASK_RUN_BASE, "error_message": "SQL error: relation not found"}
        task = ScheduledTaskRunRead(**data)
        assert task.error_message == (
            "Task execution failed. Please try again or contact support."
        )

    def test_no_error_message_unchanged(self):
        data = {**_TASK_RUN_BASE, "error_message": None}
        task = ScheduledTaskRunRead(**data)
        assert task.error_message is None

    def test_empty_error_message_unchanged(self):
        data = {**_TASK_RUN_BASE, "error_message": ""}
        task = ScheduledTaskRunRead(**data)
        assert task.error_message == ""

    def test_error_message_sanitized_from_orm_object(self):
        """Validator must also sanitize when given an ORM-like object."""

        class FakeORM:
            id = 1
            scheduled_task_id = 1
            client_id = 1
            status = "failed"
            started_at = None
            finished_at = None
            duration_ms = None
            output_text = None
            output_data = None
            error_message = "Traceback (most recent call last): ..."
            input_tokens = None
            output_tokens = None
            delivered_channels = None
            triggered_by = "scheduler"
            created_at = None

        task = ScheduledTaskRunRead.model_validate(FakeORM())
        assert task.error_message == (
            "Task execution failed. Please try again or contact support."
        )


# ---------------------------------------------------------------------------
# Module 3: src/schemas/uc_contact.py — ContactCreate.validate_contact_type_id
# ---------------------------------------------------------------------------


class TestContactCreateValidator:
    def test_client_type_requires_carrier_id(self):
        with pytest.raises(ValidationError, match="carrier_id is required"):
            ContactCreate(contact_type="client")

    def test_client_type_with_carrier_id_ok(self):
        c = ContactCreate(contact_type="client", carrier_id=1)
        assert c.carrier_id == 1

    def test_driver_type_requires_driver_id(self):
        with pytest.raises(ValidationError, match="driver_id is required"):
            ContactCreate(contact_type="driver")

    def test_driver_type_with_driver_id_ok(self):
        c = ContactCreate(contact_type="driver", driver_id=1)
        assert c.driver_id == 1
