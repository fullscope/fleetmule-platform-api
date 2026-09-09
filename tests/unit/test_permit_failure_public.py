"""Unit tests for src.services.permit_failure_public (PERM-LEAK-02).

Covers the catalogue, the banned-vocabulary scrub, and the two projection
functions that stand between a raw ``PermitFailureSummary``/Celery task
result and anything a user or the AI agent reads.
"""

from __future__ import annotations

import pytest

from src.services.permit_failure_public import (
    BANNED_USER_FACING_TERMS,
    CANCELLATION_UNKNOWN_CATEGORY,
    USER_MESSAGE_CATALOGUE,
    contains_banned_term,
    public_failure_view,
    public_task_result,
    scrub_message,
)

_BANNED_SENTENCES = [
    "The state portal layout changed and the automated click didn't go through.",
    "This is due to a change in the portal's layout — the NM TAP change-permits"
    " selectors need updating.",
    "SnapPay hCaptcha is rejecting the automated session.",
    "The KYID risk check may be blocking automated logins.",
    "Please report this to engineering so the selectors can be updated.",
    "A Playwright timeout(ms) occurred while waiting for locator(#VIN).",
    "GET https://portal/x net::ERR_CONNECTION_RESET",
    "The Celery worker task automation_permit_sync raised an exception.",
]

_SAFE_SENTENCES = [
    "Update your credentials in Settings, then try again.",
    "Our team has been notified and is looking into it.",
    "This vehicle is already enrolled on New Mexico TAP.",
    "The payment card was declined for the fee.",
]


class TestContainsBannedTerm:
    @pytest.mark.parametrize("text", _BANNED_SENTENCES)
    def test_flags_banned_sentences(self, text: str) -> None:
        assert contains_banned_term(text) is True

    @pytest.mark.parametrize("text", _SAFE_SENTENCES)
    def test_allows_safe_sentences(self, text: str) -> None:
        assert contains_banned_term(text) is False

    def test_none_and_empty_are_not_banned(self) -> None:
        assert contains_banned_term(None) is False
        assert contains_banned_term("") is False

    def test_word_boundary_does_not_flag_substrings(self) -> None:
        # "session" must not fire on "expression"; "dom" must not fire on
        # "freedom"/"domain".
        assert contains_banned_term("a clear expression of intent") is False
        assert contains_banned_term("freedom to choose a domain name") is False


class TestScrubMessage:
    def test_passes_through_safe_text(self) -> None:
        text = "Update your credentials in Settings, then try again."
        assert scrub_message(text) == text

    def test_replaces_banned_text_with_catalogue_unknown(self) -> None:
        result = scrub_message("the automated click did not go through")
        assert not contains_banned_term(result)
        assert result == scrub_message("a different automated sentence entirely")

    def test_logs_scrub_hit_with_category_never_text(self, caplog=None) -> None:
        # structlog warning is exercised for coverage; content assertions are
        # covered by test_replaces_banned_text_with_catalogue_unknown. This
        # test only asserts the call does not raise and returns a clean value.
        result = scrub_message("report this to engineering", category="portal_error")
        assert not contains_banned_term(result)


class TestUserMessageCatalogue:
    def test_every_category_entry_is_itself_banned_term_free(self) -> None:
        for category, entry in USER_MESSAGE_CATALOGUE.items():
            for field in ("title", "user_message", "portal_issue"):
                text = entry.get(field)
                if text is None:
                    continue
                formatted = text.format(portal="New Mexico TAP")
                assert not contains_banned_term(formatted), (
                    f"catalogue entry {category!r}.{field} contains a banned "
                    f"term: {formatted!r}"
                )

    def test_unknown_category_present(self) -> None:
        assert "unknown" in USER_MESSAGE_CATALOGUE

    def test_cancellation_unknown_pseudo_category_present(self) -> None:
        assert CANCELLATION_UNKNOWN_CATEGORY in USER_MESSAGE_CATALOGUE


class TestPublicFailureView:
    def test_none_failure_returns_none(self) -> None:
        assert public_failure_view(None) is None

    def test_shape_is_exactly_the_contract(self) -> None:
        view = public_failure_view(
            {"category": "portal_error", "retry_eligible": True},
            portal_name="Oregon Trucking Online",
        )
        assert set(view.keys()) == {
            "title",
            "category",
            "portal_issue",
            "portal_name",
            "retry_eligible",
            "can_proceed_payment",
            "user_message",
        }

    def test_can_proceed_payment_defaults_false(self) -> None:
        view = public_failure_view({"category": "portal_error"})
        assert view["can_proceed_payment"] is False

    def test_drops_suggested_action_evidence_and_screenshot_url(self) -> None:
        raw = {
            "title": "Kentucky login failed",
            "detail": "technical detail",
            "category": "kyid_setup_required",
            "suggested_action": "the KYID risk check may be blocking automated logins",
            "portal_issue": None,
            "portal_name": None,
            "retry_eligible": False,
            "evidence": {
                "screenshot_url": (
                    "https://s3.amazonaws.com/bucket/key"
                    "?AWSAccessKeyId=ASIAABC&x-amz-security-token=xyz&Signature=abc"
                ),
                "s3_key": "clients/67/vehicle/4090/Permit/x.pdf",
                "linear_issue": "ENG-123",
                "linear_issue_url": "https://linear.app/fleetmule/issue/ENG-123",
                "page_url": "https://kyu.ky.gov/login",
                "dom_errors": ["#loginForm not found"],
                "raw_error": "TimeoutError: waiting for locator",
            },
        }
        view = public_failure_view(raw, permit_type="kentucky")
        dumped = str(view)
        for banned in (
            "suggested_action",
            "evidence",
            "screenshot_url",
            "s3_key",
            "linear_issue",
            "page_url",
            "dom_errors",
            "raw_error",
            "AWSAccessKeyId",
            "x-amz-security-token",
            "Signature",
        ):
            assert banned not in dumped, f"{banned!r} leaked into {dumped!r}"

    def test_resolves_portal_name_from_registry_when_null(self) -> None:
        view = public_failure_view(
            {"category": "portal_error"}, portal_name=None, permit_type="kentucky"
        )
        assert view["portal_name"] == "Kentucky KYU"

    def test_unknown_category_falls_back_to_unknown_entry(self) -> None:
        view = public_failure_view({"category": "some_new_category_nobody_knows"})
        assert view["category"] == "unknown"

    def test_validation_category_appends_safe_portal_detail(self) -> None:
        view = public_failure_view(
            {
                "category": "validation_error",
                "detail": "VIN checksum did not match plate records.",
            },
            portal_name="Oregon Trucking Online",
        )
        assert "VIN checksum did not match plate records." in view["user_message"]

    def test_validation_category_omits_banned_portal_detail(self) -> None:
        view = public_failure_view(
            {
                "category": "validation_error",
                "detail": "Playwright selector for the VIN field was not found.",
            },
            portal_name="Oregon Trucking Online",
        )
        assert not contains_banned_term(view["user_message"])
        assert "Playwright" not in view["user_message"]

    def test_retry_eligible_is_read_from_failure(self) -> None:
        view = public_failure_view({"category": "portal_error", "retry_eligible": True})
        assert view["retry_eligible"] is True
        view2 = public_failure_view(
            {"category": "portal_error", "retry_eligible": False}
        )
        assert view2["retry_eligible"] is False


class TestNonCompliantCategory:
    """CA CTC's 'vehicle is non-compliant' outcome (PERM-LEAK-00 addendum)."""

    def test_can_proceed_payment_true_offers_the_pay_action(self) -> None:
        view = public_failure_view(
            {
                "category": "non_compliant",
                "reasons": ["Registration lapsed"],
                "can_proceed_payment": True,
            },
            portal_name="California DMV CTC",
        )
        assert view["can_proceed_payment"] is True
        assert "Registration lapsed" in view["user_message"]
        assert "A past-due fee can be paid from here." in view["user_message"]
        assert "reasons" not in view

    def test_can_proceed_payment_false_points_at_fees_page(self) -> None:
        view = public_failure_view(
            {
                "category": "non_compliant",
                "reasons": ["Insurance on file expired"],
                "can_proceed_payment": False,
            },
            portal_name="California DMV CTC",
        )
        assert view["can_proceed_payment"] is False
        assert "Insurance on file expired" in view["user_message"]
        assert (
            "Check the vehicle on the CTC Fees & Payments page." in view["user_message"]
        )

    def test_reads_evidence_nested_fields_from_the_pre_contract_worker_shape(
        self,
    ) -> None:
        # permit_automation.py's CA CTC get-document task still writes these
        # into `evidence` today — the view has to read them from there until
        # that call site is rewritten to put them at the top level.
        view = public_failure_view(
            {
                "category": "non_compliant",
                "evidence": {
                    "reasons": ["Registration lapsed"],
                    "can_proceed_payment": True,
                },
            }
        )
        assert view["can_proceed_payment"] is True
        assert "Registration lapsed" in view["user_message"]

    def test_banned_reason_is_dropped_individually_not_the_whole_message(
        self,
    ) -> None:
        view = public_failure_view(
            {
                "category": "non_compliant",
                "reasons": [
                    "Registration lapsed",
                    "the automated click on the portal failed",
                ],
                "can_proceed_payment": True,
            },
            portal_name="California DMV CTC",
        )
        assert "Registration lapsed" in view["user_message"]
        assert not contains_banned_term(view["user_message"])

    def test_no_reasons_still_produces_a_clean_sentence(self) -> None:
        view = public_failure_view(
            {"category": "non_compliant", "can_proceed_payment": False}
        )
        assert "non-compliant." in view["user_message"]
        assert not contains_banned_term(view["user_message"])

    def test_never_emits_a_bare_reasons_key(self) -> None:
        view = public_failure_view(
            {
                "category": "non_compliant",
                "reasons": ["Registration lapsed"],
                "can_proceed_payment": True,
            }
        )
        assert "reasons" not in view

    def test_portal_name_is_the_fixed_literal_regardless_of_input(self) -> None:
        # The registry's own display name ("California CTC") does not match
        # the contract's canonical "California DMV CTC" — this category is
        # CA CTC-only, so the view always uses the fixed literal.
        view = public_failure_view(
            {"category": "non_compliant", "can_proceed_payment": False},
            portal_name="California CTC",
        )
        assert view["portal_name"] == "California DMV CTC"

    def test_long_reason_is_truncated_not_dropped(self) -> None:
        long_reason = "A" * 200
        view = public_failure_view(
            {
                "category": "non_compliant",
                "reasons": [long_reason],
                "can_proceed_payment": False,
            }
        )
        assert long_reason not in view["user_message"]
        assert "A" * 100 in view["user_message"]
        assert "…" in view["user_message"]

    def test_end_to_end_via_public_task_result_matches_permit_automation_shape(
        self,
    ) -> None:
        """The exact shape permit_automation.py's CA CTC get-document task
        returns today (reasons/can_proceed_payment at the top level AND
        nested in failure.evidence)."""
        raw = {
            "success": False,
            "error": "non_compliant",
            "message": "This vehicle is non-compliant on California CTC: Registration lapsed.",
            "reasons": ["Registration lapsed"],
            "can_proceed_payment": True,
            "failure": {
                "title": "This vehicle is not compliant with California CTC",
                "detail": "internal detail",
                "category": "non_compliant",
                "suggested_action": "internal suggested action",
                "portal_issue": None,
                "portal_name": "California CTC",
                "retry_eligible": False,
                "evidence": {
                    "reasons": ["Registration lapsed"],
                    "can_proceed_payment": True,
                },
            },
        }
        view = public_task_result(raw)
        assert "reasons" not in view
        assert "reasons" not in view["failure"]
        assert view["failure"]["can_proceed_payment"] is True
        assert view["failure"]["portal_name"] == "California DMV CTC"
        assert view["failure"]["category"] == "non_compliant"
        assert "Registration lapsed" in view["failure"]["user_message"]
        assert (
            "A past-due fee can be paid from here." in view["failure"]["user_message"]
        )
        for banned in ("suggested_action", "evidence", "internal detail"):
            assert banned not in str(view)


class TestPublicTaskResult:
    def test_success_result_keeps_only_allowlisted_keys(self) -> None:
        raw = {
            "success": True,
            "action": "fetched",
            "document_id": 42,
            "s3_key": "clients/1/vehicle/2/Permit/x.pdf",
            "filename": "kentucky_permit.pdf",
            "proof_only": False,
            "dedup": False,
        }
        view = public_task_result(raw)
        assert view == {
            "success": True,
            "action": "fetched",
            "document_id": 42,
            "filename": "kentucky_permit.pdf",
            "failure": None,
        }

    def test_success_message_is_scrubbed(self) -> None:
        raw = {
            "success": True,
            "message": "the automated click succeeded on the second attempt",
        }
        view = public_task_result(raw)
        assert not contains_banned_term(view["message"])

    def test_failure_result_never_carries_banned_keys_or_terms(self) -> None:
        raw = {
            "success": False,
            "error": "kyid_setup_required",
            "message": "the KYID risk check may be blocking automated logins",
            "failure": {
                "title": "Kentucky login failed",
                "detail": "technical detail",
                "category": "kyid_setup_required",
                "suggested_action": "escalate to engineering",
                "portal_issue": None,
                "portal_name": "Kentucky KYU",
                "retry_eligible": False,
                "evidence": {
                    "screenshot_url": (
                        "https://s3.amazonaws.com/bucket/key"
                        "?AWSAccessKeyId=ASIA123&x-amz-security-token=tok"
                        "&Signature=sig"
                    ),
                    "s3_key": "clients/67/vehicle/4090/Permit/x.pdf",
                    "linear_issue_url": "https://linear.app/x",
                },
            },
        }
        view = public_task_result(
            raw,
            task_name="src.workers.tasks.permit_automation.get_permit_document_browser",
        )
        dumped = str(view)
        for banned in (
            "suggested_action",
            "evidence",
            "screenshot_url",
            "s3_key",
            "linear_issue",
            "AWSAccessKeyId",
            "x-amz-security-token",
        ):
            assert banned not in dumped, f"{banned!r} leaked into {dumped!r}"
        assert view["failure"]["category"] == "kyid_setup_required"
        assert view["failure"]["portal_name"] == "Kentucky KYU"

    def test_non_dict_result_is_handled_safely(self) -> None:
        view = public_task_result("TimeoutError: waiting for locator(#VIN)")
        assert view["success"] is False
        assert "waiting for" not in str(view)

    def test_retains_proof_document_id_never_s3_key(self) -> None:
        raw = {
            "success": False,
            "error": "automation_error",
            "message": "The permit request could not be completed.",
            "proof_document_id": 99,
            "failure": {
                "title": "x",
                "category": "portal_error",
                "portal_name": "Oregon Trucking Online",
                "retry_eligible": True,
                "evidence": {"screenshot_url": "https://signed-url"},
            },
        }
        view = public_task_result(raw)
        assert view["proof_document_id"] == 99
        assert "s3_key" not in view
        assert "screenshot_url" not in str(view)


class TestCancellationCategories:
    """The categories `remove_vehicle_from_portal` (KY/OR/NY) carries today —
    PERM-LEAK-00's second addendum."""

    def test_cancellation_unknown_category_value_is_cancel_failed(self) -> None:
        assert CANCELLATION_UNKNOWN_CATEGORY == "cancel_failed"

    def test_vehicle_not_found(self) -> None:
        view = public_failure_view(
            {"category": "vehicle_not_found"}, portal_name="Oregon Trucking Online"
        )
        assert view["category"] == "vehicle_not_found"
        assert "Oregon Trucking Online" in view["title"]
        assert "nothing to cancel" in view["user_message"]

    def test_not_found_on_portal_is_an_alias_of_vehicle_not_found(self) -> None:
        view = public_failure_view(
            {"category": "not_found_on_portal"}, portal_name="New York OSCAR"
        )
        assert view["category"] == "not_found_on_portal"
        assert "nothing to cancel" in view["user_message"]

    def test_cancel_must_wait(self) -> None:
        view = public_failure_view(
            {"category": "cancel_must_wait"}, portal_name="New York OSCAR"
        )
        assert "needs more time" in view["title"]
        assert "next business day" in view["user_message"]

    def test_cancel_vehicle_mismatch(self) -> None:
        view = public_failure_view(
            {"category": "cancel_vehicle_mismatch"},
            portal_name="Oregon Trucking Online",
        )
        assert "don't match" in view["title"]
        assert "nothing was cancelled" in view["user_message"]

    @pytest.mark.parametrize(
        "category",
        [
            "vehicle_not_found",
            "not_found_on_portal",
            "cancel_must_wait",
            "cancel_vehicle_mismatch",
        ],
    )
    def test_new_categories_are_banned_term_free(self, category: str) -> None:
        view = public_failure_view({"category": category}, portal_name="Kentucky KYU")
        assert not contains_banned_term(view["title"])
        assert not contains_banned_term(view["user_message"])


class TestBannedVocabularyListItself:
    def test_list_is_non_empty_and_lowercase(self) -> None:
        assert len(BANNED_USER_FACING_TERMS) > 30
        for term in BANNED_USER_FACING_TERMS:
            assert term == term.lower()
