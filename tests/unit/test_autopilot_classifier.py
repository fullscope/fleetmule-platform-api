"""What survives the classifier's own sanitization of a raw model verdict.

No model call — ``_sanitize`` is a pure function over the verdict, and it is
where the decisions that downstream code depends on are enforced.
"""

from fleetmule_core.models.autopilot import MessageCategory

from src.services.autopilot.classifier import (
    ClaimFields,
    MessageTriageOutput,
    _sanitize,
)


def _verdict(**overrides) -> MessageTriageOutput:
    base = {
        "category": MessageCategory.claims,
        "subtype": "new-claim-notice",
        "confidence": 0.9,
        "summary": "A claim notice.",
        "urgency": "routine",
    }
    return MessageTriageOutput(**{**base, **overrides})


class TestTheLossObjectSurvivesWhereItMatters:
    def test_a_claims_message_always_has_one(self):
        # Downstream code reads it unconditionally; a null here would make
        # every consumer null-check for a case that should not exist.
        assert _sanitize(_verdict(claim=None)).claim is not None

    def test_an_accident_report_keeps_its_loss_detail_under_safety(self):
        # The report is filed under safety, but it is the first notice of loss
        # and the only message that will ever describe the scene. Dropping the
        # object here would send the claim spine an empty dict.
        verdict = _verdict(
            category=MessageCategory.safety,
            subtype="accident-report",
            claim=ClaimFields(location="3JVV+VWF", city="Tulare"),
        )
        sanitized = _sanitize(verdict)
        assert sanitized.claim is not None
        assert sanitized.claim.city == "Tulare"

    def test_an_unrelated_category_still_drops_it(self):
        verdict = _verdict(
            category=MessageCategory.dispatch,
            subtype="rate-confirmation",
            claim=ClaimFields(claim_number="CLM-1"),
        )
        assert _sanitize(verdict).claim is None

    def test_unclassified_is_pinned_to_zero_and_stripped(self):
        verdict = _verdict(
            category=MessageCategory.unclassified,
            subtype="accident-report",
            confidence=0.99,
            claim=ClaimFields(location="somewhere"),
        )
        sanitized = _sanitize(verdict)
        # A confident-looking score on a message the model just said it could
        # not place would let a downstream floor check pass.
        assert sanitized.confidence == 0.0
        assert sanitized.claim is None

    def test_confidence_is_clamped(self):
        assert _sanitize(_verdict(confidence=1.7)).confidence == 1.0
        assert _sanitize(_verdict(confidence=-0.3)).confidence == 0.0

    def test_the_subtype_is_normalized_before_the_intake_check(self):
        # The model returning "Accident Report" must key the same pattern — and
        # must keep its loss object — as "accident-report".
        verdict = _verdict(
            category=MessageCategory.safety,
            subtype="Accident Report",
            claim=ClaimFields(city="Tulare"),
        )
        sanitized = _sanitize(verdict)
        assert sanitized.subtype == "accident-report"
        assert sanitized.claim is not None
