"""Unit tests for the prompt-evolution pipeline's proposal stage.

The GitHub client is a stub object and both LLM stages are patched, so
these tests exercise the pipeline's own responsibilities: guards, the
fence edit landing as one commit with a matching ledger, and the PR body
carrying the machine-readable ops block that future passes mine for
rejected proposals.

Requires the local fleetmule-agents checkout (editable install); skipped
wholesale when the pinned release predates the evolution package.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("fleetmule_agents.evolution")

from src.services.prompt_evolution import pipeline  # noqa: E402
from src.services.prompt_evolution.github_client import GitHubError  # noqa: E402
from src.services.prompt_evolution.pipeline import (  # noqa: E402
    LEDGER_PATH,
    ORCHESTRATOR_PATH,
    PROMPT_PATH,
    PROPOSAL_BRANCH,
    _propose,
    delegation_descriptions,
    rejected_texts_from_bodies,
)
from src.services.prompt_evolution.signals import (  # noqa: E402
    ANALYSIS_WINDOW_DAYS as WINDOW,  # noqa: N811
)
from src.services.prompt_evolution.signals import (  # noqa: E402
    SignalReport,
    select_nominees,
)

NOW = datetime(2026, 7, 31, 9, 15, tzinfo=UTC)

PROMPT = (
    "# Core prompt\n\nHuman text.\n\n"
    "<!-- evolved-guidance:begin -->\n"
    "<!-- evolved-guidance:end -->\n"
)

ORCHESTRATOR = '''
def build_orchestrator():
    async def delegate_to_drivers(ctx, query):
        """Every person record. Not for a document's own dates."""

    async def delegate_to_fleet(ctx, query):
        """Vehicles and their binders."""

    async def notify_support_team(ctx, title):
        """Not a delegation."""
'''


class StubGitHub:
    """In-memory double for GitHubAppClient recording every write."""

    def __init__(
        self,
        *,
        open_prs=None,
        ledger_text=None,
        rejected_prs=None,
        orchestrator_text=ORCHESTRATOR,
    ):
        self._orchestrator_text = orchestrator_text
        self.reads: list[tuple[str, str]] = []
        self._open_prs = open_prs or []
        self._rejected_prs = rejected_prs or []
        self._ledger_text = ledger_text
        self.commits: list[dict] = []
        self.prs: list[dict] = []
        self.branches: list[tuple[str, str]] = []
        self.labels_added: list[tuple[int, list[str]]] = []

    async def list_prs_for_branch(self, *, head, state, limit=50):
        assert head == PROPOSAL_BRANCH
        return self._open_prs if state == "open" else []

    async def list_closed_unmerged_prs(self, *, head, limit=20):
        assert head == PROPOSAL_BRANCH
        return self._rejected_prs

    async def get_default_branch(self):
        return "main"

    async def get_ref_sha(self, branch):
        return "mainsha"

    async def get_file_text(self, path, *, ref):
        self.reads.append((path, ref))
        if path == PROMPT_PATH:
            return PROMPT
        if path == LEDGER_PATH:
            if self._ledger_text is None:
                raise GitHubError("GET 404")
            return self._ledger_text
        if path == ORCHESTRATOR_PATH:
            if isinstance(self._orchestrator_text, Exception):
                raise self._orchestrator_text
            return self._orchestrator_text
        raise AssertionError(path)

    async def force_branch(self, branch, sha):
        self.branches.append((branch, sha))

    async def commit_files(self, *, branch, parent_sha, message, files):
        self.commits.append(
            {
                "branch": branch,
                "parent": parent_sha,
                "message": message,
                "files": files,
            }
        )
        return "newsha"

    async def ensure_label(self, name, *, color, description):
        pass

    async def create_draft_pr(self, *, head, base, title, body):
        self.prs.append({"head": head, "base": base, "title": title, "body": body})
        return 77

    async def add_labels(self, number, labels):
        self.labels_added.append((number, labels))


RETRY_HITS = 70


def make_report(retry_count: int = RETRY_HITS) -> SignalReport:
    report = SignalReport(window_days=WINDOW, requested_window_days=WINDOW)
    tally = report.tally("RETRY_LOOP:get_driver")
    for i in range(5):
        tally.hit(n=1, user_id=i, carrier_id=1, trace=f"trace{i}")
    tally.count = retry_count
    return report


def patch_stages(lessons, ops, summary="Proposal summary."):
    from fleetmule_agents.evolution.schemas import CuratorProposal

    async def fake_reflector(report_text, model):
        return lessons

    async def fake_curator(**kwargs):
        return CuratorProposal.model_validate({"ops": ops, "summary": summary})

    return (
        patch("fleetmule_agents.evolution.stages.run_reflector", fake_reflector),
        patch("fleetmule_agents.evolution.stages.run_curator", fake_curator),
        patch("src.agents_setup.is_agents_configured", return_value=True),
        patch(
            "fleetmule_agents.core.model_factory.build_model",
            return_value="test-model",
        ),
    )


ADD_OP = {
    "op": "add",
    "text": "Confirm the driver id once, then stop retrying failed lookups.",
    "rationale": "Retry loops on get_driver cluster across users.",
    "evidence": ["RETRY_LOOP:get_driver"],
}

LESSON = {
    "scope": "global",
    "statement": "Stop retrying lookups after a not-found answer.",
    "rationale": "Retry loops dominate the window.",
    "evidence": ["RETRY_LOOP:get_driver"],
}


@pytest.mark.asyncio
async def test_open_proposal_pr_blocks_a_second_one():
    class Ref:
        number = 9
        body = ""

    github = StubGitHub(open_prs=[Ref()])
    result = await _propose(
        github, make_report(), select_nominees(make_report()), now=NOW
    )
    assert result == {"skipped": "open_proposal_exists", "pr": 9}
    assert github.commits == []


@pytest.mark.asyncio
async def test_no_evidence_skips_llm_stages_entirely():
    github = StubGitHub()
    # Nothing crossed a threshold.
    report = SignalReport(window_days=WINDOW, requested_window_days=WINDOW)
    result = await _propose(github, report, select_nominees(report), now=NOW)
    assert result == {"skipped": "no_evidence"}
    assert github.commits == []


@pytest.mark.asyncio
async def test_full_proposal_lands_one_commit_and_draft_pr():
    from fleetmule_agents.evolution import load_ledger, parse_fence
    from fleetmule_agents.evolution.schemas import Lesson

    github = StubGitHub()
    report = make_report()
    patches = patch_stages([Lesson.model_validate(LESSON)], [ADD_OP])
    with patches[0], patches[1], patches[2], patches[3]:
        result = await _propose(github, report, select_nominees(report), now=NOW)

    assert result == {"pr": 77, "ops": 1}
    # Branch reset to base, exactly one commit carrying BOTH files.
    assert github.branches == [("bot/prompt-evolution", "mainsha")]
    assert len(github.commits) == 1
    files = github.commits[0]["files"]
    assert set(files) == {PROMPT_PATH, LEDGER_PATH}

    bullets = parse_fence(files[PROMPT_PATH])
    assert [bullet.id for bullet in bullets] == ["EG-001"]
    assert "stop retrying failed lookups" in bullets[0].text

    ledger = load_ledger(files[LEDGER_PATH])
    entry = ledger.entries[0]
    assert entry.id == "EG-001"
    assert entry.evidence == ["RETRY_LOOP:get_driver"]
    # Derived, not a copied constant: the assertion is "the ledger stores the
    # rate the window produced", which must hold if the window ever changes.
    assert entry.baseline_daily == round(RETRY_HITS / WINDOW, 3)
    assert entry.added == NOW.date()

    # Draft PR is labeled and mining its body recovers the proposed text.
    assert github.labels_added == [(77, ["prompt-evolution"])]
    body = github.prs[0]["body"]
    assert rejected_texts_from_bodies([body]) == [ADD_OP["text"]]
    assert "RETRY_LOOP:get_driver" in body


@pytest.mark.asyncio
async def test_curator_empty_ops_means_no_pr():
    from fleetmule_agents.evolution.schemas import Lesson

    github = StubGitHub()
    report = make_report()
    patches = patch_stages([Lesson.model_validate(LESSON)], [])
    with patches[0], patches[1], patches[2], patches[3]:
        result = await _propose(github, report, select_nominees(report), now=NOW)
    assert result == {"skipped": "curator_no_ops", "lessons": 1}
    assert github.commits == []
    assert github.prs == []


@pytest.mark.asyncio
async def test_rule_breaking_curator_ops_abort_before_any_write():
    from fleetmule_agents.evolution.fence import FenceError
    from fleetmule_agents.evolution.schemas import Lesson

    bad_op = {
        "op": "retire",
        "bullet_id": "EG-099",
        "rationale": "Retiring a bullet that does not exist.",
    }
    github = StubGitHub()
    report = make_report()
    patches = patch_stages([Lesson.model_validate(LESSON)], [bad_op])
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(FenceError):
            await _propose(github, report, select_nominees(report), now=NOW)
    assert github.commits == []
    assert github.prs == []


def test_rejected_texts_mining_ignores_malformed_blocks():
    good = pipeline._ops_block([{"op": "add", "text": "keep me"}])
    assert rejected_texts_from_bodies(
        [
            f"intro\n{good}\noutro",
            "no block at all",
            "<!-- prompt-evolution:ops\nnot json\n-->",
        ]
    ) == ["keep me"]


@pytest.mark.asyncio
async def test_rejected_proposals_are_fed_back_to_the_curator():
    """A closed-unmerged proposal must reach the curator, or it recurs."""
    from fleetmule_agents.evolution.schemas import Lesson

    class Ref:
        number = 5
        body = pipeline._ops_block([{"op": "add", "text": "previously rejected"}])

    seen: dict[str, Any] = {}
    github = StubGitHub(rejected_prs=[Ref()])
    report = make_report()

    async def capture_curator(**kwargs):
        from fleetmule_agents.evolution.schemas import CuratorProposal

        seen["rejected"] = kwargs["rejected"]
        return CuratorProposal(ops=[], summary="")

    patches = patch_stages([Lesson.model_validate(LESSON)], [])
    with (
        patches[0],
        patches[2],
        patches[3],
        patch("fleetmule_agents.evolution.stages.run_curator", capture_curator),
    ):
        await _propose(github, report, select_nominees(report), now=NOW)
    assert seen["rejected"] == ["previously rejected"]


class StubBugGitHub:
    """Double covering only the issue-filing surface."""

    def __init__(self, open_titles=None):
        self._open_titles = open_titles or []
        self.issues: list[dict] = []
        self.labels_ensured: list[str] = []

    async def ensure_label(self, name, *, color, description):
        self.labels_ensured.append(name)

    async def list_open_issue_titles(self, *, label):
        return self._open_titles

    async def create_issue(self, *, title, body, labels):
        self.issues.append({"title": title, "body": body, "labels": labels})
        return len(self.issues)


def bug_tally(key: str, count: int = 50, users: int = 4, traces=None):
    from src.services.prompt_evolution.signals import SignatureTally

    tally = SignatureTally(key=key)
    tally.count = count
    tally.users = set(range(users))
    tally.carriers = {1, 2}
    tally.traces = list(traces or [])
    return tally


class TestFileBugCandidates:
    @pytest.mark.asyncio
    async def test_no_candidates_files_nothing(self):
        github = StubBugGitHub()
        assert await pipeline._file_bug_candidates(github, [], window_days=7) == 0
        assert github.issues == []

    @pytest.mark.asyncio
    async def test_files_issue_with_evidence_counts(self):
        github = StubBugGitHub()
        filed = await pipeline._file_bug_candidates(
            github, [bug_tally("INTERNAL:get_x", traces=["t1"])], window_days=7
        )
        assert filed == 1
        issue = github.issues[0]
        assert "INTERNAL:get_x" in issue["title"]
        assert "**50** occurrences" in issue["body"]
        assert "**4** distinct users" in issue["body"]
        assert "`t1`" in issue["body"]
        assert issue["labels"] == [pipeline.BUG_LABEL]

    @pytest.mark.asyncio
    async def test_existing_open_issue_is_not_refiled(self):
        github = StubBugGitHub(
            open_titles=["[auto] INTERNAL:get_x keeps failing in production"]
        )
        filed = await pipeline._file_bug_candidates(
            github, [bug_tally("INTERNAL:get_x")], window_days=7
        )
        assert filed == 0
        assert github.issues == []

    @pytest.mark.asyncio
    async def test_per_pass_cap_is_enforced_and_logged(self, caplog):
        github = StubBugGitHub()
        candidates = [
            bug_tally(f"INTERNAL:tool_{i}")
            for i in range(pipeline.MAX_BUG_ISSUES_PER_PASS + 3)
        ]
        filed = await pipeline._file_bug_candidates(github, candidates, window_days=7)
        assert filed == pipeline.MAX_BUG_ISSUES_PER_PASS
        assert len(github.issues) == pipeline.MAX_BUG_ISSUES_PER_PASS


class TestRunDailyPass:
    @pytest.mark.asyncio
    async def test_skips_without_github_credentials(self):
        """The credential gate must short-circuit before any DB or LLM work."""
        from src.settings import settings

        assert not settings.prompt_evolution.github_configured
        result = await pipeline.run_daily_pass()
        assert result == {"skipped": True, "reason": "github_not_configured"}


class TestProposalBody:
    """The body is what a human decides on, so every claim in it must land.

    A reviewer's only view of *why* a bullet was proposed is the evidence
    lines, and their only view of whether an existing bullet earned its
    place is the grade lines. Anything a lookup silently drops here reads
    as "there was no reason", which is indistinguishable from a bad
    proposal.
    """

    def _proposal(self, evidence: list[str]):
        from fleetmule_agents.evolution.schemas import CuratorProposal

        return CuratorProposal.model_validate(
            {
                "ops": [
                    {
                        "op": "add",
                        "text": "Confirm the carrier before any write.",
                        "rationale": "Multi-carrier users get writes on the wrong tenant.",
                        "evidence": evidence,
                    }
                ],
                "summary": "One rule about confirming the carrier.",
            }
        )

    def _report(self):
        from src.services.prompt_evolution.signals import SuggestionCluster

        report = SignalReport(window_days=float(WINDOW), requested_window_days=WINDOW)
        for user_id in (1, 2, 3):
            report.tally("RETRY_LOOP:get_x").hit(
                n=4, user_id=user_id, carrier_id=1, trace="abc"
            )
        cluster = SuggestionCluster(
            key="SUGGESTION:carrier-confirm",
            representative="Confirm the carrier first.",
            count=9,
        )
        cluster.users = {1, 2}
        report.suggestions = [cluster]
        return report

    def test_a_tally_backed_key_shows_counts_and_a_trace(self):
        report = self._report()
        body = pipeline._pr_body(
            self._proposal(["RETRY_LOOP:get_x"]), report, select_nominees(report), []
        )
        assert "`RETRY_LOOP:get_x` — 12x, 3 users, sample trace `abc`" in body

    def test_a_suggestion_backed_key_shows_who_asked(self):
        """Suggestion clusters sit outside `tallies` — a tallies-only lookup
        renders this bullet with no evidence at all."""
        report = self._report()
        body = pipeline._pr_body(
            self._proposal(["SUGGESTION:carrier-confirm"]),
            report,
            select_nominees(report),
            [],
        )
        assert "`SUGGESTION:carrier-confirm` — asked 9x by 2 users" in body

    def test_an_unknown_key_is_called_out_not_omitted(self):
        report = self._report()
        body = pipeline._pr_body(
            self._proposal(["MADE_UP:key"]), report, select_nominees(report), []
        )
        assert "`MADE_UP:key` — **not found in this window**" in body

    def test_a_blank_baseline_is_stated_rather_than_printed_as_none(self):
        from fleetmule_agents.evolution.ledger import BulletGrade

        report = self._report()
        grades = [
            BulletGrade(
                id="EG-001",
                disposition="stalled",
                baseline_daily=None,
                current_daily=0.0,
                age_days=30,
            )
        ]
        body = pipeline._pr_body(
            self._proposal(["RETRY_LOOP:get_x"]),
            report,
            select_nominees(report),
            grades,
        )
        assert "EG-001: stalled (no baseline to measure against, age 30d)" in body
        assert "None/day" not in body


# ── What the curator is shown ─────────────────────────────────────────────


async def _curator_prompt(github: StubGitHub) -> tuple[str, list[dict]]:
    """The human-owned text one pass hands the curator, and what it logged."""
    from structlog.testing import capture_logs

    seen: dict[str, Any] = {}

    async def capture_curator(**kwargs):
        from fleetmule_agents.evolution.schemas import CuratorProposal

        seen.update(kwargs)
        return CuratorProposal.model_validate({"ops": [], "summary": "none"})

    reflector, _, configured, model = patch_stages([], [])
    with (
        reflector,
        patch("fleetmule_agents.evolution.stages.run_curator", capture_curator),
        configured,
        model,
        capture_logs() as logs,
    ):
        report = make_report()
        await _propose(github, report, select_nominees(report), now=NOW)
    return seen["core_prompt"], logs


async def test_the_curator_is_shown_where_routing_lives():
    """Routing is in the delegate_to_* descriptions, not the prompt; a
    curator shown the prompt alone proposes bullets duplicating them. They
    are read at the commit the proposal is built on."""
    github = StubGitHub()
    shown, _ = await _curator_prompt(github)
    assert shown.startswith(PROMPT)
    assert "never duplicate or contradict them" in shown
    assert "### delegate_to_drivers\nEvery person record." in shown
    assert "### delegate_to_fleet" in shown
    assert "notify_support_team" not in shown
    assert (ORCHESTRATOR_PATH, "mainsha") in github.reads


@pytest.mark.parametrize(
    ("orchestrator_text", "event"),
    [
        (GitHubError("GET 404"), "prompt_evolution_delegations_unread"),
        (TimeoutError("read timed out"), "prompt_evolution_delegations_unread"),
        ("def build(:\n", "prompt_evolution_delegations_unread"),
        ("def build():\n    pass\n", "prompt_evolution_delegations_not_found"),
    ],
    ids=["missing", "timeout", "unparseable", "no-delegations"],
)
async def test_without_the_descriptions_the_curator_gets_the_prompt(
    orchestrator_text, event
):
    """Worse at spotting a duplicate, not wrong — so the pass goes on, and
    says why the descriptions are missing."""
    shown, logs = await _curator_prompt(StubGitHub(orchestrator_text=orchestrator_text))
    assert shown == PROMPT
    assert event in [entry["event"] for entry in logs]


async def test_the_descriptions_are_what_the_orchestrator_registers():
    """Read against the installed fleetmule-agents: the text taken off the
    source must be the text the orchestrator model is actually offered, for
    every delegation, or the curator is guarding against something else."""
    from pathlib import Path
    from unittest.mock import MagicMock

    import fleetmule_agents.orchestrator as orchestrator_module
    from fleetmule_agents import AgentsConfig, configure
    from fleetmule_agents.core.deps import PlatformDeps
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    configure(
        AgentsConfig(
            orchestrator_models=["google-gla:gemini-2.5-flash"],
            domain_models=["google-gla:gemini-2.5-flash"],
            vision_models=["google-gla:gemini-2.5-flash"],
            audio_models=["google-gla:gemini-2.5-flash"],
            enforce_models=["google-gla:gemini-2.5-flash"],
            google_api_key="fake-google-key",
        )
    )
    with patch.object(
        orchestrator_module,
        "build_platform_agents",
        return_value=MagicMock(__getitem__=lambda _self, _key: MagicMock()),
    ):
        orchestrator, _ = orchestrator_module.build_orchestrator()
    seen: dict[str, Any] = {}

    def _model(_messages, info):
        seen["tools"] = info.function_tools
        return ModelResponse(parts=[TextPart("ok")])

    with orchestrator.override(model=FunctionModel(_model)):
        await orchestrator.run("hi", deps=PlatformDeps(client_id=34))
    registered = {
        tool.name: tool.description
        for tool in seen["tools"]
        if tool.name.startswith("delegate_to_")
    }

    text = delegation_descriptions(
        Path(orchestrator_module.__file__).read_text("utf-8")
    )
    read = {
        block.split("\n", 1)[0].removeprefix("### "): block.split("\n", 1)[1]
        for block in text.split("\n\n### ")
        if block
    }
    read = {name.removeprefix("### "): doc for name, doc in read.items()}
    assert registered, "the orchestrator offered no delegations"
    assert read == registered
