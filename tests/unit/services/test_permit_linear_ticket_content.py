"""What a permit failure ticket actually says.

A ticket that reaches Linear but does not carry the failure is a ticket
someone still has to reproduce by hand, and permit failures cannot be
reproduced by hand — the portal has moved on, the browser is gone, and the
carrier is not going to click "Get Permit" again to help. So the body is the
product here, and these tests pin what has to be in it: the carrier and the
unit by name, the picture of the page that stalled, the portal conversation,
and the worker's own log for the run.
"""

from __future__ import annotations

import json

import pytest
from fleetmule_core.integrations.linear import issue_filer

from src.services import permit_linear_service
from src.services.permit_linear_service import (
    _DESCRIPTION_MAX_CHARS,
    _LOG_TAIL_CHARS,
    _TRACE_TAIL_CHARS,
    report_permit_failure_to_linear,
)

FAILURE = {
    "title": "The Oregon Trucking Online portal did not respond as expected",
    "detail": "Oregon Trucking Online did not load one of the pages needed.",
    "category": "portal_unavailable",
    "suggested_action": "Try again in a few minutes.",
    "portal_issue": "The Oregon Trucking Online portal is having issues right now",
    "evidence": {"raw_error": "TimeoutError: Timeout 15000ms exceeded"},
}


@pytest.fixture
def filed(monkeypatch):
    """Run the real filing path against a stub Linear, capturing what it sends.

    Returns a callable: ``await filed(**kwargs)`` reports one failure and
    hands back the ``(title, description)`` the reporter would have created.
    """
    monkeypatch.setattr(permit_linear_service, "linear_filing_enabled", lambda: True)
    monkeypatch.setattr(
        permit_linear_service, "_engineering_team", lambda: "Engineering"
    )
    sent: dict = {}

    class _Svc:
        def is_configured(self) -> bool:
            return True

        async def find_open_issue_by_fingerprint(self, *args, **kwargs):
            return None

        async def create_issue(self, title, description, **kwargs):
            sent["title"] = title
            sent["description"] = description
            return {
                "id": "uuid",
                "identifier": "ENG-1",
                "url": "https://linear.app/x/ENG-1",
            }

    monkeypatch.setattr(issue_filer, "get_linear_service", lambda: _Svc())

    async def _granted(*args, **kwargs) -> bool:
        return True

    monkeypatch.setattr(issue_filer, "_claim", _granted)

    async def _run(**overrides):
        kwargs = {
            "carrier_id": 7,
            "vehicle_id": 42,
            "permit_type": "oregon",
            "error_code": "portal_unavailable",
            "user_message": "The portal did not respond.",
            "failure": dict(FAILURE),
        }
        kwargs.update(overrides)
        await report_permit_failure_to_linear(**kwargs)
        return sent["title"], sent["description"]

    return _run


def _stub_context(monkeypatch, **fields):
    """Stand in for the carrier/vehicle lookup with a fixed answer."""
    resolved = {
        "carrier_name": None,
        "unit_number": None,
        "vin": None,
        "vehicle_id": None,
    }
    resolved.update(fields)

    async def _context(carrier_id, vehicle_id, *, vin=None):
        return resolved

    monkeypatch.setattr(permit_linear_service, "_load_context", _context)


class TestNamingTheCarrierAndUnit:
    async def test_title_and_table_name_them_rather_than_printing_ids(
        self, filed, monkeypatch
    ):
        _stub_context(
            monkeypatch,
            carrier_name="Acme Trucking",
            unit_number="104",
            vin="1FUJA6CK",
            vehicle_id=42,
        )

        title, body = await filed()

        assert title == (
            "[Permits] Oregon Trucking Online get permit document failed "
            "(portal_unavailable) — Unit 104 @ Acme Trucking"
        )
        assert "| Carrier | **Acme Trucking** (id 7) |" in body
        assert "| Vehicle | **Unit 104** (id 42) |" in body
        assert "| VIN | `1FUJA6CK` |" in body

    async def test_a_vin_only_failure_resolves_the_unit_from_the_vin(
        self, filed, monkeypatch
    ):
        """Inventory fetch iterates what the *portal* listed — no vehicle_id."""
        _stub_context(
            monkeypatch,
            carrier_name="Acme Trucking",
            unit_number="104",
            vin="1FUJA6CK",
            vehicle_id=42,
        )

        title, body = await filed(vehicle_id=None, vin="1FUJA6CK")

        assert "Unit 104 @ Acme Trucking" in title
        assert "| Vehicle | **Unit 104** (id 42) |" in body

    async def test_a_vin_matching_no_vehicle_of_ours_is_still_reported(
        self, filed, monkeypatch
    ):
        """A permit failing for a unit we have no row for is interesting, not blank."""
        _stub_context(monkeypatch, carrier_name="Acme Trucking", vin="1FUJA6CK")

        title, body = await filed(vehicle_id=None, vin="1FUJA6CK")

        assert "VIN 1FUJA6CK @ Acme Trucking" in title
        assert "| Vehicle | not in our fleet records — see VIN |" in body
        assert "| VIN | `1FUJA6CK` |" in body

    async def test_an_unknown_carrier_says_so_instead_of_naming_id_zero(
        self, filed, monkeypatch
    ):
        _stub_context(monkeypatch)

        title, body = await filed(carrier_id=None, vehicle_id=None)

        assert "@ unknown carrier" in title
        assert "| Carrier | unknown |" in body
        assert "carrier #0" not in body
        assert "id 0" not in body

    async def test_a_carrier_row_that_vanished_is_reported_as_such(
        self, filed, monkeypatch
    ):
        """Not the same thing as "no carrier" — a triager should see the id."""
        _stub_context(monkeypatch, vehicle_id=42)

        _title, body = await filed()

        assert "| Carrier | id 7 (name not found) |" in body
        assert "| Vehicle | id 42 (unit number not found) |" in body


class TestScreenshot:
    async def test_the_image_is_embedded_and_linked(self, filed, monkeypatch):
        _stub_context(monkeypatch, carrier_name="Acme", unit_number="104")

        _title, body = await filed(
            screenshot_url="https://s3/shot.png",
            page_url="https://oregon.example/checkout",
        )

        assert "![Portal page at failure](https://s3/shot.png)" in body
        assert "[Open screenshot](https://s3/shot.png)" in body
        assert "Captured on `https://oregon.example/checkout`." in body
        assert "| Portal page at failure | `https://oregon.example/checkout` |" in body

    async def test_a_non_failure_capture_is_captioned_honestly(
        self, filed, monkeypatch
    ):
        """A mid-run confirmation page must not be sold as the page that broke."""
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed(
            screenshot_url="https://s3/shot.png", screenshot_at_failure=False
        )

        assert "## Last portal page captured during this run" in body
        assert "## Screenshot at point of failure" not in body
        assert "not necessarily the one that broke" in body
        assert "![Last portal page captured](https://s3/shot.png)" in body

    async def test_a_missing_screenshot_explains_when_that_is_expected(
        self, filed, monkeypatch
    ):
        """ "No screenshot" should tell a triager whether to worry about it."""
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed()

        assert "## Screenshot at point of failure" in body
        assert "_No screenshot was captured for this failure._" in body
        assert "HTTP-only call with no browser page open" in body


class TestLogAndTrace:
    async def test_the_worker_log_is_rendered_and_linked(self, filed, monkeypatch):
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed(
            action_log="09:00:01 INFO or_wmt_login_ok\n09:00:09 WARNING or_wmt_timeout",
            action_log_url="https://s3/worker_log.txt",
        )

        assert "## Worker log for this run" in body
        assert "[Download the full log](https://s3/worker_log.txt)" in body
        assert "09:00:09 WARNING or_wmt_timeout" in body

    async def test_a_long_log_keeps_its_tail_and_says_it_was_cut(
        self, filed, monkeypatch
    ):
        """The failure is at the end; the head is in the linked full log."""
        _stub_context(monkeypatch, carrier_name="Acme")
        log = "x" * (_LOG_TAIL_CHARS + 5000) + "\nTHE FAILING LINE"

        _title, body = await filed(
            action_log=log, action_log_url="https://s3/worker_log.txt"
        )

        assert "THE FAILING LINE" in body
        assert f"Showing the last {_LOG_TAIL_CHARS:,} characters" in body

    async def test_the_portal_request_trace_is_rendered(self, filed, monkeypatch):
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed(
            http_trace="09:00:03 200 GET https://or/login\n09:00:09 503 POST https://or/cart"
        )

        assert "## Portal request trace" in body
        assert "503 POST https://or/cart" in body

    async def test_sections_are_omitted_when_nothing_was_captured(
        self, filed, monkeypatch
    ):
        """An empty "Worker log" heading is worse than no heading."""
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed()

        assert "## Worker log for this run" not in body
        assert "## Portal request trace" not in body


class TestEvidenceIsNotDuplicated:
    async def test_structured_evidence_is_not_repeated_in_the_json_blob(
        self, filed, monkeypatch
    ):
        """Each artifact gets one section; the JSON blob is what is left over."""
        _stub_context(monkeypatch, carrier_name="Acme")
        failure = dict(FAILURE)
        failure["evidence"] = {
            "screenshot_url": "https://s3/shot.png",
            "action_log": "noise",
            "http_trace": "noise",
            "page_url": "https://or/x",
            "permit_id": 91,
        }

        _title, body = await filed(
            failure=failure, screenshot_url="https://s3/shot.png"
        )

        evidence_section = body.split("## Evidence")[1].split("##")[0]
        assert '"permit_id": 91' in evidence_section
        assert "screenshot_url" not in evidence_section
        assert "http_trace" not in evidence_section
        # The screenshot still appears — once, in its own section.
        assert body.count("https://s3/shot.png") == 2

    async def test_long_technical_evidence_keeps_its_own_section(
        self, filed, monkeypatch
    ):
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed()

        assert "## raw_error" in body
        assert "TimeoutError: Timeout 15000ms exceeded" in body


class TestTheEvidenceDictIsRedacted:
    """The one channel core's capture scope never sees.

    The log and the request trace are scrubbed on the way *into* the capture
    buffer, because the buffer itself is what gets uploaded. A portal client's
    ``failure["evidence"]`` dict takes neither route: it is built by hand and
    returned, and it lands in this body unaltered. A Linear issue is readable
    by the whole workspace and outlives the session it describes, so a live
    portal token pasted into one is a credential leak with a permalink.
    """

    async def test_a_dumped_signin_envelope_loses_its_tokens(self, filed, monkeypatch):
        _stub_context(monkeypatch, carrier_name="Acme")
        failure = dict(FAILURE)
        failure["evidence"] = {
            "ky_kyu_login_sih_response_body": json.dumps(
                {"authId": "AQIC5wM2LY4Sfcx", "tokenId": "SSOTOKEN-abc123"}
            )
        }

        _title, body = await filed(failure=failure)

        assert "AQIC5wM2LY4Sfcx" not in body
        assert "SSOTOKEN-abc123" not in body
        # The field name survives — knowing *which* call answered is the half
        # of this that makes the ticket useful.
        assert "ky_kyu_login_sih_response_body" in body

    async def test_a_long_technical_value_is_scrubbed_before_it_is_truncated(
        self, filed, monkeypatch
    ):
        """Order matters: a secret must not survive by sitting past the cut.

        Truncating first would leave the tail unexamined, so a longer response
        that pushed the same token into frame would print it.
        """
        _stub_context(monkeypatch, carrier_name="Acme")
        failure = dict(FAILURE)
        failure["evidence"] = {
            "raw_error": "x" * 3900 + ' access_token="AQIC5wM2LY4Sfcx"'
        }

        _title, body = await filed(failure=failure)

        assert "AQIC5wM2LY4Sfcx" not in body

    async def test_a_raw_page_url_keeps_its_shape_not_its_token(
        self, filed, monkeypatch
    ):
        """Portal clients stash a bare `page.url`; mid-SSO that is the session."""
        _stub_context(monkeypatch, carrier_name="Acme")

        _title, body = await filed(
            page_url=(
                "https://kyid.ky.gov/sso/SAML2/POST"
                "?SAMLRequest=fZJRb4IwFIX%2FCul7oQVFbNTEzSwzcVvi3B72UqBVEqB1bXHu"
                "&RelayState=9c1f2b7e4a8d0c3f5e6b1a2d"
            )
        )

        assert "9c1f2b7e4a8d0c3f5e6b1a2d" not in body
        assert "fZJRb4IwFIX" not in body
        # Still navigable: the host and path are what a triager reads it for.
        assert "https://kyid.ky.gov/sso/SAML2/POST" in body

    async def test_an_ordinary_evidence_value_is_left_alone(self, filed, monkeypatch):
        _stub_context(monkeypatch, carrier_name="Acme")
        failure = dict(FAILURE)
        failure["evidence"] = {"vin": "1FUJGLDR4CLBP8834", "permit_id": 91}

        _title, body = await filed(failure=failure)

        assert "1FUJGLDR4CLBP8834" in body
        assert '"permit_id": 91' in body


class TestBodyIsBounded:
    async def test_runaway_inputs_are_capped_section_by_section(
        self, filed, monkeypatch
    ):
        """A portal that dumps 200KB of markup must not dump it into Linear.

        Each section carries its own cap, so no single runaway input can push
        the body anywhere near the whole-body backstop — which is the point:
        the backstop exists for a section added later without one, not as the
        thing that normally does the trimming.
        """
        _stub_context(monkeypatch, carrier_name="Acme")
        failure = dict(FAILURE)
        failure["evidence"] = {f"key_{i}": "v" * 500 for i in range(500)}
        failure["evidence"]["raw_error"] = "R" * 200_000

        _title, body = await filed(
            failure=failure,
            action_log="L" * 200_000,
            http_trace="T" * 200_000,
        )

        assert len(body) < _DESCRIPTION_MAX_CHARS
        assert body.count("L") <= _LOG_TAIL_CHARS + 100
        assert body.count("T") <= _TRACE_TAIL_CHARS + 100
        assert body.count("R") <= 4100

    def test_the_whole_body_backstop_trims_and_says_so(self):
        """Directly, since no current section can reach it on its own."""
        body = permit_linear_service._format_description(
            portal_label="Oregon Trucking Online",
            operation="Get permit document",
            carrier_id=7,
            carrier_name="Acme",
            vehicle_id=42,
            unit_number="104",
            vin="1FUJ",
            permit_type="oregon",
            error_code="portal_unavailable",
            user_message="x" * (_DESCRIPTION_MAX_CHARS + 5000),
            failure={},
            screenshot_url=None,
            screenshot_at_failure=True,
            action_log=None,
            action_log_url=None,
            http_trace=None,
            page_url=None,
            task_id=None,
            user_id=None,
            auto_retry=False,
        )

        assert body.endswith("_…issue body truncated._")


class TestRepeatOccurrences:
    async def test_a_repeat_comment_links_this_occurrence_s_own_evidence(
        self, monkeypatch
    ):
        """A fresher screenshot often shows a portal that has since moved on."""
        monkeypatch.setattr(
            permit_linear_service, "linear_filing_enabled", lambda: True
        )
        monkeypatch.setattr(
            permit_linear_service, "_engineering_team", lambda: "Engineering"
        )
        _stub_context(monkeypatch, carrier_name="Acme")
        comments: list[tuple] = []

        class _Svc:
            def is_configured(self) -> bool:
                return True

            async def find_open_issue_by_fingerprint(self, *args, **kwargs):
                return {
                    "id": "uuid",
                    "identifier": "ENG-1",
                    "url": "https://linear.app/x/ENG-1",
                    "occurrences": 1,
                }

            async def add_comment(self, issue_id, body):
                comments.append((issue_id, body))

            @staticmethod
            def render_occurrence_comment(occurrence, detail=None):
                from fleetmule_core.integrations.linear import LinearService

                return LinearService.render_occurrence_comment(occurrence, detail)

        monkeypatch.setattr(issue_filer, "get_linear_service", lambda: _Svc())

        filing = await report_permit_failure_to_linear(
            carrier_id=7,
            vehicle_id=42,
            permit_type="oregon",
            error_code="portal_unavailable",
            user_message="The portal did not respond.",
            failure=dict(FAILURE),
            screenshot_url="https://s3/second_shot.png",
            action_log_url="https://s3/second_log.txt",
        )

        assert filing.action == "bumped"
        body = comments[0][1]
        assert "[Screenshot from this occurrence](https://s3/second_shot.png)" in body
        assert "[Worker log from this occurrence](https://s3/second_log.txt)" in body
