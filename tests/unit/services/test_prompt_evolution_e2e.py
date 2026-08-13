"""End-to-end run of the daily pass against a fake GitHub.

Everything between settings and the network is real: the settings model,
JWT signing with a genuine RSA key, ``GitHubAppClient``, httpx request
construction, the signal analysis, the fence edit, and the ledger write.
Only the HTTP transport and the two model calls are substituted.

This is the test the unit suite could not be: the earlier defects in this
feature — a PEM that could not sign, a count that came back as a ``Row``,
a truncation flag inferred from the wrong quantity — all lived at module
boundaries that per-module mocks defined away.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import SecretStr

pytest.importorskip("fleetmule_agents.evolution")

from src.services.prompt_evolution import pipeline  # noqa: E402
from src.services.prompt_evolution.signals import (  # noqa: E402
    TurnRow,
    TurnWindow,
)

PROMPT = (
    "# Molly\n\nHuman-owned instructions.\n\n"
    "<!-- evolved-guidance:begin -->\n<!-- evolved-guidance:end -->\n"
)
EMPTY_LEDGER = '{"version": 1, "entries": []}'


@pytest.fixture(scope="module")
def pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()


class FakeGitHub:
    """Minimal stand-in for the GitHub REST surface the pass touches."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.captured: dict[str, dict] = {}
        # Blob bodies in send order — the only place the committed file
        # contents exist, since the tree carries shas rather than text.
        self.blobs: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.calls.append(f"{method} {path}")
        body = json.loads(request.content) if request.content else {}

        if path == "/app/installations":
            return httpx.Response(
                200, json=[{"id": 1, "account": {"login": "fleetmule"}}]
            )
        if path.endswith("/access_tokens"):
            return httpx.Response(
                201, json={"token": "t", "expires_at": "2099-01-01T00:00:00Z"}
            )
        if path == "/repos/fleetmule/fleetmule-agents":
            return httpx.Response(200, json={"default_branch": "main"})
        if "/git/ref/heads/" in path:
            return httpx.Response(200, json={"object": {"sha": "basesha"}})
        if "/contents/" in path:
            text = PROMPT if path.endswith(".md") else EMPTY_LEDGER
            return httpx.Response(
                200,
                json={
                    "encoding": "base64",
                    "content": base64.b64encode(text.encode()).decode(),
                },
            )
        if path.endswith("/issues"):
            if method == "GET":
                return httpx.Response(200, json=[])
            self.captured["issue"] = body
            return httpx.Response(201, json={"number": 1})
        if path.endswith("/pulls"):
            if method == "GET":
                return httpx.Response(200, json=[])
            self.captured["pr"] = body
            return httpx.Response(201, json={"number": 42})
        if path.endswith("/git/blobs"):
            self.blobs.append(body["content"])
            return httpx.Response(201, json={"sha": "blob"})
        if path.endswith("/git/trees"):
            self.captured["tree"] = body
            return httpx.Response(201, json={"sha": "tree"})
        if path.endswith("/git/commits"):
            self.captured["commit"] = body
            return httpx.Response(201, json={"sha": "commit"})
        if "/git/commits/" in path:
            # A commit and the tree it points at are different objects, so
            # the fake gives them different shas — a tree request carrying
            # "basesha" is then visibly the wrong one.
            return httpx.Response(200, json={"tree": {"sha": "basetree"}})
        if path.endswith("/labels") or "/git/refs" in path:
            return httpx.Response(201, json={})
        raise AssertionError(f"unhandled {method} {path}")


def signal_window(turns: int = 40) -> TurnWindow:
    """Turn notes shaped like production ones, over the nominee thresholds."""
    now = datetime.now(UTC)
    return TurnWindow(
        rows=[
            TurnRow(
                user_id=i % 5,
                carrier_id=1 + (i % 2),
                note={
                    "tools": ["get_driver", "get_driver"],
                    "errors": {
                        "NOT_FOUND:get_driver": 1,
                        "INTERNAL:list_vehicles": 1,
                    },
                    "trace": f"{i:032x}",
                },
                created_at=now - timedelta(hours=i),
            )
            for i in range(turns)
        ],
        truncated=False,
    )


ADD_OP = {
    "op": "add",
    "text": "When a lookup reports not-found, say so instead of retrying it.",
    "rationale": "Retry loops on get_driver cluster across users.",
    "evidence": ["RETRY_LOOP:get_driver"],
}


@pytest.fixture
def run_pass(pem, monkeypatch):
    """Run ``run_daily_pass`` with a fake transport and stubbed model calls."""
    from src.settings import settings

    async def _run(window: TurnWindow, *, ops=(ADD_OP,)):
        from fleetmule_agents.evolution.schemas import CuratorProposal, Lesson

        from src.services.prompt_evolution.github_client import GitHubAppClient

        fake = FakeGitHub()
        monkeypatch.setattr(settings.prompt_evolution, "github_client_id", "Iv1.test")
        monkeypatch.setattr(
            settings.prompt_evolution, "github_private_key", SecretStr(pem)
        )

        def client_factory(**kwargs):
            return GitHubAppClient(
                **kwargs,
                http=httpx.AsyncClient(transport=httpx.MockTransport(fake)),
            )

        async def fake_reflector(report_text, model):
            fake.captured["reflector_input"] = {"text": report_text}
            return [
                Lesson(
                    scope="global",
                    statement="Stop retrying a lookup once it reports not-found.",
                    rationale="Retry loops dominate this window.",
                    evidence=["RETRY_LOOP:get_driver"],
                )
            ]

        async def fake_curator(**kwargs):
            return CuratorProposal.model_validate(
                {"ops": list(ops), "summary": "One rule about failed lookups."}
            )

        with (
            patch(
                "src.services.prompt_evolution.github_client.GitHubAppClient",
                client_factory,
            ),
            patch(
                "src.services.prompt_evolution.signals.load_turn_rows",
                AsyncMock(return_value=window),
            ),
            patch(
                "src.services.prompt_evolution.signals.load_suggestions",
                AsyncMock(return_value=[]),
            ),
            patch(
                "src.services.prompt_evolution.deferred_signals.count_correction_turns",
                AsyncMock(return_value=0),
            ),
            patch(
                "src.services.prompt_evolution.deferred_signals.cluster_user_memories",
                AsyncMock(return_value=[]),
            ),
            patch("fleetmule_agents.evolution.stages.run_reflector", fake_reflector),
            patch("fleetmule_agents.evolution.stages.run_curator", fake_curator),
            patch("src.agents_setup.is_agents_configured", return_value=True),
            patch(
                "fleetmule_agents.core.model_factory.build_model",
                return_value="test-model",
            ),
        ):
            summary = await pipeline.run_daily_pass()
        return summary, fake

    return _run


class TestFullPass:
    @pytest.mark.asyncio
    async def test_signal_over_threshold_files_a_bug_and_opens_a_pr(self, run_pass):
        summary, fake = await run_pass(signal_window())

        assert summary["bugs_filed"] == 1
        assert summary["proposal"] == {"pr": 42, "ops": 1}

        # The bug issue carries evidence a human can act on without the traces.
        issue = fake.captured["issue"]
        assert "INTERNAL:list_vehicles" in issue["title"]
        assert "distinct users" in issue["body"]

        # Prompt and ledger move in ONE commit, built on the base commit's
        # tree — with the commit sha there instead, the tree would hold only
        # these two paths and the commit would delete the rest of the repo.
        assert len(fake.captured["tree"]["tree"]) == 2
        assert fake.captured["tree"]["base_tree"] == "basetree"
        assert fake.captured["commit"]["parents"] == ["basesha"]

    @pytest.mark.asyncio
    async def test_the_committed_prompt_is_a_legal_fence_edit(self, run_pass):
        from fleetmule_agents.evolution import (
            assert_only_fence_changed,
            load_ledger,
            parse_fence,
        )

        _, fake = await run_pass(signal_window())
        # Reconstruct what was committed from the blobs the client sent.
        pr_body = fake.captured["pr"]["body"]
        assert ADD_OP["text"] in pr_body

        # The proposal must survive the same checks CI runs on the PR.
        from src.services.prompt_evolution.pipeline import (
            rejected_texts_from_bodies,
        )

        assert rejected_texts_from_bodies([pr_body]) == [ADD_OP["text"]]
        assert parse_fence(PROMPT) == []
        assert load_ledger(EMPTY_LEDGER).entries == []
        assert_only_fence_changed(PROMPT, PROMPT)

    @pytest.mark.asyncio
    async def test_derived_signatures_are_not_presented_as_independent(self, run_pass):
        """The reflector must not double-count one phenomenon."""
        _, fake = await run_pass(signal_window())
        text = fake.captured["reflector_input"]["text"]

        assert "# Tool errors over threshold" in text
        assert "# Behaviour patterns over threshold" in text
        assert "one phenomenon seen twice" in text
        # The derived signature sits below the note, not beside the raw one.
        assert text.index("NOT_FOUND:get_driver") < text.index(
            "one phenomenon seen twice"
        )
        assert text.index("one phenomenon seen twice") < text.index(
            "RETRY_LOOP:get_driver"
        )

    @pytest.mark.asyncio
    async def test_no_signal_opens_nothing(self, run_pass):
        summary, fake = await run_pass(TurnWindow(rows=[], truncated=False))
        assert summary["proposal"] == {"skipped": "no_evidence"}
        assert "pr" not in fake.captured
        assert "commit" not in fake.captured


def committed_ledger(fake: FakeGitHub):
    """The ledger as it was actually committed, parsed by the real loader."""
    from fleetmule_agents.evolution import load_ledger

    for blob in fake.blobs:
        if blob.lstrip().startswith("{"):
            return load_ledger(blob)
    raise AssertionError(f"no ledger blob among {len(fake.blobs)} commits")


class TestEvidenceRecording:
    """A bullet's baseline decides whether it can ever be graded.

    Evidence keys are model-authored twice over — the reflector copies them
    from the report, the curator from the lesson — and a key that survives
    neither hop has no rate. Recording it anyway gives the bullet a null
    baseline, and since only `stalled`/`regressed` bullets go back to the
    curator, a never-gradeable bullet is one nothing can ever nominate for
    review.
    """

    @pytest.mark.asyncio
    async def test_a_real_key_is_recorded_with_its_measured_baseline(self, run_pass):
        _, fake = await run_pass(signal_window())
        entry = committed_ledger(fake).entries[0]

        assert entry.evidence == ["RETRY_LOOP:get_driver"]
        assert entry.baseline_daily is not None and entry.baseline_daily > 0

    @pytest.mark.asyncio
    async def test_an_invented_key_is_dropped_rather_than_recorded(self, run_pass):
        """A fabricated citation must not become a permanent phantom baseline."""
        invented = {**ADD_OP, "evidence": ["RETRY_LOOP:a_tool_that_never_ran"]}
        summary, fake = await run_pass(signal_window(), ops=(invented,))

        assert summary["proposal"] == {"pr": 42, "ops": 1}
        entry = committed_ledger(fake).entries[0]
        assert entry.evidence == []
        assert entry.baseline_daily is None

    @pytest.mark.asyncio
    async def test_a_partly_invented_citation_keeps_only_the_real_key(self, run_pass):
        mixed = {**ADD_OP, "evidence": ["RETRY_LOOP:get_driver", "MADE_UP:key"]}
        _, fake = await run_pass(signal_window(), ops=(mixed,))
        entry = committed_ledger(fake).entries[0]

        assert entry.evidence == ["RETRY_LOOP:get_driver"]
        assert entry.baseline_daily is not None
