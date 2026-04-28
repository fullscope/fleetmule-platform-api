"""Unit tests for pure helper functions in esign/public and UC messages modules.

No database, no async — pure function assertions only.
"""

from __future__ import annotations

from types import SimpleNamespace

from fleetmule_core.models.uc_message import ChannelType

from src.api.v1.endpoints.public import (
    _W9_LLC_CODE_MAP,
    _W9_TAX_CLASS_MAP,
    _get_signer_role,
    _preprocess_overlay_field_values,
)
from src.api.v1.endpoints.uc_messages import _resolve_channel_type, _resolve_sender_info


class TestPreprocessOverlayFieldValues:
    """Tests for _preprocess_overlay_field_values()."""

    def _call(self, field_values: dict, overlay_config: dict | None = None) -> dict:
        return _preprocess_overlay_field_values(field_values, overlay_config or {})

    def test_empty_field_values_returns_empty_dict(self):
        """Empty input → empty output (no keys added for missing tax/ssn/ein)."""
        result = self._call({})
        assert result == {}

    def test_c_corporation_sets_tax_class_c_corp(self):
        """C Corporation tax classification maps to tax_class_c_corp = 'true'."""
        result = self._call({"tax_classification": "C Corporation"})
        assert result["tax_class_c_corp"] == "true"
        assert "llc_tax_code" not in result

    def test_individual_sole_proprietor_sets_tax_class_individual(self):
        """Individual/sole proprietor maps to tax_class_individual = 'true'."""
        result = self._call(
            {"tax_classification": "Individual/sole proprietor or single-member LLC"}
        )
        assert result["tax_class_individual"] == "true"
        assert "llc_tax_code" not in result

    def test_llc_c_corporation_sets_checkbox_and_code_c(self):
        """LLC - C corporation → tax_class_llc = 'true' AND llc_tax_code = 'C'."""
        result = self._call({"tax_classification": "LLC - C corporation"})
        assert result["tax_class_llc"] == "true"
        assert result["llc_tax_code"] == "C"

    def test_llc_s_corporation_sets_code_s(self):
        """LLC - S corporation → llc_tax_code = 'S'."""
        result = self._call({"tax_classification": "LLC - S corporation"})
        assert result["tax_class_llc"] == "true"
        assert result["llc_tax_code"] == "S"

    def test_llc_partnership_sets_code_p(self):
        """LLC - Partnership → llc_tax_code = 'P'."""
        result = self._call({"tax_classification": "LLC - Partnership"})
        assert result["tax_class_llc"] == "true"
        assert result["llc_tax_code"] == "P"

    def test_unknown_tax_class_adds_no_checkbox_or_llc_code(self):
        """Unknown tax_classification value → no checkbox or llc_tax_code added."""
        result = self._call({"tax_classification": "Unicorn Entity"})
        assert "llc_tax_code" not in result
        # None of the known checkbox IDs should be present
        for checkbox_id in _W9_TAX_CLASS_MAP.values():
            assert checkbox_id not in result

    def test_ssn_with_dashes_split_into_three_parts(self):
        """SSN '123-45-6789' splits into ssn_1='123', ssn_2='45', ssn_3='6789'."""
        result = self._call({"ssn": "123-45-6789"})
        assert result["ssn_1"] == "123"
        assert result["ssn_2"] == "45"
        assert result["ssn_3"] == "6789"

    def test_ssn_too_short_does_not_split(self):
        """SSN with fewer than 9 digits → no ssn_1/ssn_2/ssn_3 added."""
        result = self._call({"ssn": "123-45"})  # only 5 digits
        assert "ssn_1" not in result
        assert "ssn_2" not in result
        assert "ssn_3" not in result

    def test_ein_with_dash_split_into_two_parts(self):
        """EIN '12-3456789' splits into ein_1='12', ein_2='3456789'."""
        result = self._call({"ein": "12-3456789"})
        assert result["ein_1"] == "12"
        assert result["ein_2"] == "3456789"

    def test_original_dict_not_mutated(self):
        """The original field_values dict is not modified — a new dict is returned."""
        original = {"tax_classification": "C Corporation", "ssn": "123-45-6789"}
        original_copy = dict(original)
        result = self._call(original)
        assert original == original_copy
        assert result is not original

    def test_combined_tax_ssn_ein_all_processed(self):
        """All three transforms (tax class, SSN, EIN) applied together."""
        field_values = {
            "tax_classification": "LLC - S corporation",
            "ssn": "111-22-3333",
            "ein": "98-7654321",
        }
        result = self._call(field_values)
        # Tax classification
        assert result["tax_class_llc"] == "true"
        assert result["llc_tax_code"] == "S"
        # SSN split
        assert result["ssn_1"] == "111"
        assert result["ssn_2"] == "22"
        assert result["ssn_3"] == "3333"
        # EIN split
        assert result["ein_1"] == "98"
        assert result["ein_2"] == "7654321"


class TestGetSignerRole:
    """Tests for _get_signer_role()."""

    def _make_signer(self, order: int):
        return SimpleNamespace(order=order)

    def test_none_fields_definition_returns_signer(self):
        """None fields_definition → default role 'signer'."""
        signer = self._make_signer(1)
        assert _get_signer_role(signer, None) == "signer"

    def test_empty_dict_fields_definition_returns_signer(self):
        """Empty dict fields_definition → default role 'signer'."""
        signer = self._make_signer(1)
        assert _get_signer_role(signer, {}) == "signer"

    def test_matching_order_returns_role(self):
        """Matching order entry → returns the defined role string."""
        signer = self._make_signer(1)
        fields_definition = {"signer_roles": [{"order": 1, "role": "primary_signer"}]}
        assert _get_signer_role(signer, fields_definition) == "primary_signer"

    def test_no_matching_order_returns_signer(self):
        """No entry with matching order → default role 'signer'."""
        signer = self._make_signer(99)
        fields_definition = {"signer_roles": [{"order": 1, "role": "primary_signer"}]}
        assert _get_signer_role(signer, fields_definition) == "signer"

    def test_role_def_without_role_key_returns_signer(self):
        """Matching order but missing 'role' key → default role 'signer'."""
        signer = self._make_signer(2)
        fields_definition = {
            "signer_roles": [{"order": 2}]  # no "role" key
        }
        assert _get_signer_role(signer, fields_definition) == "signer"

    def test_multiple_roles_picks_correct_by_order(self):
        """Multiple signer_roles entries — correct one selected by order."""
        signer = self._make_signer(2)
        fields_definition = {
            "signer_roles": [
                {"order": 1, "role": "driver"},
                {"order": 2, "role": "co_signer"},
                {"order": 3, "role": "witness"},
            ]
        }
        assert _get_signer_role(signer, fields_definition) == "co_signer"


class TestResolveChannelType:
    """Tests for _resolve_channel_type()."""

    def _make_inbox(
        self,
        email=None,
        agentmail_mailbox_id=None,
        telegram_id=None,
        phone_number=None,
    ):
        return SimpleNamespace(
            email=email,
            agentmail_mailbox_id=agentmail_mailbox_id,
            telegram_id=telegram_id,
            phone_number=phone_number,
        )

    def test_explicit_value_overrides_inbox(self):
        """When explicit channel_type is given, it is returned regardless of inbox."""
        inbox = self._make_inbox(telegram_id="123456")
        assert _resolve_channel_type(inbox, explicit="email") == "email"

    def test_email_inbox_returns_email(self):
        """Inbox with email address → ChannelType.email."""
        inbox = self._make_inbox(email="agent@example.com")
        assert _resolve_channel_type(inbox) == ChannelType.email

    def test_agentmail_mailbox_id_returns_email(self):
        """Inbox with agentmail_mailbox_id → ChannelType.email."""
        inbox = self._make_inbox(agentmail_mailbox_id="mailbox-abc")
        assert _resolve_channel_type(inbox) == ChannelType.email

    def test_telegram_inbox_returns_telegram(self):
        """Inbox with telegram_id → ChannelType.telegram."""
        inbox = self._make_inbox(telegram_id="987654321")
        assert _resolve_channel_type(inbox) == ChannelType.telegram

    def test_phone_inbox_returns_sms(self):
        """Inbox with phone_number → ChannelType.sms."""
        inbox = self._make_inbox(phone_number="+15550001234")
        assert _resolve_channel_type(inbox) == ChannelType.sms

    def test_empty_inbox_returns_none(self):
        """Inbox with no channel fields set → None."""
        inbox = self._make_inbox()
        assert _resolve_channel_type(inbox) is None

    def test_email_checked_before_telegram(self):
        """Email takes priority over telegram when both are set."""
        inbox = self._make_inbox(email="agent@example.com", telegram_id="987654321")
        assert _resolve_channel_type(inbox) == ChannelType.email

    def test_both_email_and_telegram_returns_email(self):
        """Email field wins over telegram_id (first-match priority)."""
        inbox = self._make_inbox(
            email="agent@example.com",
            telegram_id="111222333",
            phone_number="+15550009999",
        )
        result = _resolve_channel_type(inbox)
        assert result == ChannelType.email


class TestResolveSenderInfo:
    """Tests for _resolve_sender_info()."""

    def test_full_name_and_email_returned(self):
        """User with first_name, last_name, email → full name and email."""
        user = SimpleNamespace(
            first_name="Alice", last_name="Smith", email="alice@example.com"
        )
        name, email = _resolve_sender_info(user)
        assert name == "Alice Smith"
        assert email == "alice@example.com"

    def test_first_name_only(self):
        """User with only first_name (no last_name) → single name token."""
        user = SimpleNamespace(
            first_name="Bob", last_name=None, email="bob@example.com"
        )
        name, email = _resolve_sender_info(user)
        assert name == "Bob"
        assert email == "bob@example.com"

    def test_last_name_only(self):
        """User with only last_name (no first_name) → single name token."""
        user = SimpleNamespace(
            first_name=None, last_name="Jones", email="jones@example.com"
        )
        name, email = _resolve_sender_info(user)
        assert name == "Jones"
        assert email == "jones@example.com"

    def test_neither_first_nor_last_name_returns_none_name(self):
        """User with neither first_name nor last_name → name is None."""
        user = SimpleNamespace(
            first_name=None, last_name=None, email="anon@example.com"
        )
        name, email = _resolve_sender_info(user)
        assert name is None
        assert email == "anon@example.com"

    def test_no_email_returns_none_email(self):
        """User without email attribute → email is None."""
        user = SimpleNamespace(first_name="Carol", last_name="White")
        name, email = _resolve_sender_info(user)
        assert name == "Carol White"
        assert email is None

    def test_both_name_and_email_none_returns_none_tuple(self):
        """User with no name parts and no email → (None, None)."""
        user = SimpleNamespace(first_name=None, last_name=None, email=None)
        name, email = _resolve_sender_info(user)
        assert name is None
        assert email is None
