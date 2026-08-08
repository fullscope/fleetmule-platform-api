"""Unit tests for _apply_ai_flag and _apply_ai_pass helpers."""

from __future__ import annotations

from types import SimpleNamespace

from src.workers.tasks.screening_ai_review import _apply_ai_flag, _apply_ai_pass

# ── _apply_ai_flag ───────────────────────────────────────────────────────────


class TestApplyAiFlag:
    """Tests for _apply_ai_flag — sets step status when AI flags issues."""

    def test_mvr_sets_result_to_review(self):
        driver = SimpleNamespace(mvr_result="pass", mvr_status=None)
        _apply_ai_flag(driver, "mvr")
        assert driver.mvr_result == "review"

    def test_mvr_overwrites_any_existing_result(self):
        driver = SimpleNamespace(mvr_result="clear", mvr_status=None)
        _apply_ai_flag(driver, "mvr")
        assert driver.mvr_result == "review"

    def test_mvr_report_ready_becomes_consider_on_flag(self):
        """A TazWorks report already marked report_ready is downgraded to
        consider when the AI flags an issue."""
        driver = SimpleNamespace(mvr_result="pass", mvr_status="report_ready")
        _apply_ai_flag(driver, "mvr")
        assert driver.mvr_result == "review"
        assert driver.mvr_status == "consider"

    def test_psp_sets_result_to_review(self):
        driver = SimpleNamespace(psp_result="pass")
        _apply_ai_flag(driver, "psp")
        assert driver.psp_result == "review"

    def test_psp_overwrites_any_existing_result(self):
        driver = SimpleNamespace(psp_result="clear")
        _apply_ai_flag(driver, "psp")
        assert driver.psp_result == "review"

    def test_clearinghouse_is_noop(self):
        driver = SimpleNamespace(clearinghouse_result="not_prohibited")
        _apply_ai_flag(driver, "clearinghouse")
        assert driver.clearinghouse_result == "not_prohibited"

    def test_cdl_review_sets_failed(self):
        driver = SimpleNamespace(cdl_review_status=None)
        _apply_ai_flag(driver, "cdl_review")
        assert driver.cdl_review_status == "failed"

    def test_cdl_review_overwrites_verified(self):
        driver = SimpleNamespace(cdl_review_status="verified")
        _apply_ai_flag(driver, "cdl_review")
        assert driver.cdl_review_status == "failed"

    def test_unknown_screening_type_is_noop(self):
        driver = SimpleNamespace()
        _apply_ai_flag(driver, "unknown_type")
        # No attribute should be set
        assert not hasattr(driver, "cdl_review_status")


# ── _apply_ai_pass ───────────────────────────────────────────────────────────


class TestApplyAiPass:
    """Tests for _apply_ai_pass — clears AI flags on re-run pass."""

    def test_mvr_clears_review_to_pass(self):
        driver = SimpleNamespace(mvr_result="review", mvr_status=None)
        _apply_ai_pass(driver, "mvr")
        assert driver.mvr_result == "pass"

    def test_mvr_does_not_overwrite_provider_pass(self):
        driver = SimpleNamespace(mvr_result="pass", mvr_status=None)
        _apply_ai_pass(driver, "mvr")
        assert driver.mvr_result == "pass"

    def test_mvr_does_not_overwrite_provider_fail(self):
        driver = SimpleNamespace(mvr_result="fail", mvr_status=None)
        _apply_ai_pass(driver, "mvr")
        assert driver.mvr_result == "fail"

    def test_mvr_report_ready_becomes_clear_on_pass(self):
        """A TazWorks report already marked report_ready is upgraded to
        clear when the AI re-run passes."""
        driver = SimpleNamespace(mvr_result="review", mvr_status="report_ready")
        _apply_ai_pass(driver, "mvr")
        assert driver.mvr_result == "pass"
        assert driver.mvr_status == "clear"

    def test_psp_clears_review_to_pass(self):
        driver = SimpleNamespace(psp_result="review")
        _apply_ai_pass(driver, "psp")
        assert driver.psp_result == "pass"

    def test_psp_does_not_overwrite_provider_pass(self):
        driver = SimpleNamespace(psp_result="pass")
        _apply_ai_pass(driver, "psp")
        assert driver.psp_result == "pass"

    def test_psp_does_not_overwrite_provider_fail(self):
        driver = SimpleNamespace(psp_result="fail")
        _apply_ai_pass(driver, "psp")
        assert driver.psp_result == "fail"

    def test_clearinghouse_is_noop(self):
        driver = SimpleNamespace(clearinghouse_result="prohibited")
        _apply_ai_pass(driver, "clearinghouse")
        assert driver.clearinghouse_result == "prohibited"

    def test_cdl_review_clears_failed_to_verified(self):
        driver = SimpleNamespace(
            cdl_review_status="failed", cdl_review_notes="AI flagged: ..."
        )
        _apply_ai_pass(driver, "cdl_review")
        assert driver.cdl_review_status == "verified"
        assert driver.cdl_review_notes is None

    def test_cdl_review_overwrites_any_status(self):
        """AI pass always sets verified for CDL (no external provider)."""
        driver = SimpleNamespace(cdl_review_status="verified", cdl_review_notes=None)
        _apply_ai_pass(driver, "cdl_review")
        assert driver.cdl_review_status == "verified"
        assert driver.cdl_review_notes is None

    def test_unknown_screening_type_is_noop(self):
        driver = SimpleNamespace()
        _apply_ai_pass(driver, "unknown_type")
        assert not hasattr(driver, "cdl_review_status")
