"""The daily prompt-evolution pass.

Order of operations, each stage isolated so one failure cannot sink the
rest:

1. **Gather** — one window of turn notes, suggestion audit rows, and the
   deferred context signals, all from Postgres.
2. **Analyze** — deterministic tallies and threshold selection (no LLM).
3. **File bugs** — code-shaped clusters become GitHub issues, deduplicated
   against open ones, enriched from Logfire while the traces still exist.
4. **Propose** — behaviour-shaped clusters go through the reflector and
   curator; surviving delta ops are applied to the fence fetched from the
   repo's default branch and land as ONE commit (prompt + ledger) on a
   fixed bot branch behind a draft PR.

Guards, all enforced here or in the fence library: at most one open
proposal PR; ops only ever touch the fence; the ledger and prompt move
together; previously rejected proposals are re-fed to the curator so they
are not re-proposed. Shipping a proposal stays a human act — merge, then
the normal manual release.
"""

from __future__ import annotations

import ast
import json
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import structlog

from src.settings import settings

if TYPE_CHECKING:
    # Type-only: every fleetmule_agents import in this repo is deferred to
    # runtime so the app stays importable when the pinned agents version
    # predates a new module. Importing them under TYPE_CHECKING keeps the
    # signatures below honest without reintroducing that coupling.
    from fleetmule_agents.evolution.ledger import BulletGrade
    from fleetmule_agents.evolution.schemas import CuratorProposal

    from src.services.prompt_evolution.github_client import GitHubAppClient
    from src.services.prompt_evolution.signals import (
        Nominees,
        SignalReport,
        SignatureTally,
    )

logger = structlog.get_logger(__name__)

PROMPT_PATH = "src/fleetmule_agents/data/prompts/orchestrator_global.md"
# Routing lives in the orchestrator's delegate_to_* descriptions rather than
# in the prompt, so the curator reads them too, at the commit the proposal is
# built on: shown the prompt alone it would propose routing bullets that
# duplicate or contradict them.
ORCHESTRATOR_PATH = "src/fleetmule_agents/orchestrator.py"
LEDGER_PATH = "src/fleetmule_agents/data/prompts/orchestrator_global.ledger.json"

# The repository whose prompt this pass curates. A constant, not a setting:
# the file paths above, the fence format, and the CI guard that enforces it
# are all specific to this repo, so an env var pointing elsewhere would be a
# setting that cannot actually work.
TARGET_REPO = "fleetmule/fleetmule-agents"

PROPOSAL_BRANCH = "bot/prompt-evolution"
PROPOSAL_LABEL = "prompt-evolution"
BUG_LABEL = "auto-bug-candidate"

MAX_BUG_ISSUES_PER_PASS = 5

# Machine-readable ops block embedded in every proposal PR body; closed-
# unmerged PRs are mined through this exact shape to build the rejected
# ledger, so the markers must stay stable.
_OPS_BLOCK_RE = re.compile(r"<!-- prompt-evolution:ops\n(.*?)\n-->", re.DOTALL)


def _ops_block(ops_payload: list[dict[str, Any]]) -> str:
    return "<!-- prompt-evolution:ops\n" + json.dumps(ops_payload, indent=2) + "\n-->"


def _declared_description(node: ast.AsyncFunctionDef | ast.FunctionDef) -> str | None:
    """The description a ``delegate_to_*`` decorator sets with
    ``description=delegate_description("<name>")``, which replaces the docstring
    as the tool description. Built from the installed agents package (the scopes
    and capability index are data there, not source in ``orchestrator.py``)."""
    for deco in node.decorator_list:
        if not isinstance(deco, ast.Call):
            continue
        for kw in deco.keywords:
            value = kw.value
            if (
                kw.arg == "description"
                and isinstance(value, ast.Call)
                and getattr(value.func, "id", None) == "delegate_description"
                and value.args
                and isinstance(value.args[0], ast.Constant)
            ):
                from fleetmule_agents.rest.capability_index import (  # noqa: PLC0415
                    delegate_description,
                )

                return delegate_description(value.args[0].value)
    return None


def delegation_descriptions(source: str) -> str:
    """The description of every ``delegate_to_*`` function in ``orchestrator.py``.

    The delegations are closures inside ``build_orchestrator`` whose
    docstrings are their tool descriptions, or, when the decorator passes
    ``description=delegate_description(...)``, that generated description. They
    are read off the source rather than imported, which is also what lets this
    read the revision being curated instead of the installed release.
    ``test_prompt_evolution_pipeline`` compares this against the registered
    tools.
    """
    blocks = [
        f"### {node.name}\n{doc}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)
        and node.name.startswith("delegate_to_")
        and (doc := _declared_description(node) or ast.get_docstring(node))
    ]
    return "\n\n".join(sorted(blocks))


async def _curator_context(
    github: GitHubAppClient, prompt_text: str, *, ref: str
) -> str:
    """The human-owned text the curator must not duplicate: the prompt, and
    the delegation descriptions the routing lives in.

    Without the descriptions the curator still works, on the prompt alone —
    worse at spotting a duplicate, not wrong — so any failure to read them is
    logged rather than allowed to stop the pass.
    """
    try:
        routing = delegation_descriptions(
            await github.get_file_text(ORCHESTRATOR_PATH, ref=ref)
        )
    except Exception:
        logger.warning(
            "prompt_evolution_delegations_unread", path=ORCHESTRATOR_PATH, exc_info=True
        )
        return prompt_text
    if not routing:
        logger.warning("prompt_evolution_delegations_not_found", path=ORCHESTRATOR_PATH)
        return prompt_text
    # Nested under the prompt rather than a section of its own: the curator
    # is told never to duplicate or contradict the human-owned prompt, and
    # these descriptions are that too.
    return (
        f"{prompt_text}\n\n## Delegation tool descriptions — also human-owned: "
        f"never duplicate or contradict them\n\n{routing}"
    )


def rejected_texts_from_bodies(bodies: list[str]) -> list[str]:
    """Pull previously proposed bullet texts out of closed PR bodies."""
    texts: list[str] = []
    for body in bodies:
        match = _OPS_BLOCK_RE.search(body or "")
        if match is None:
            continue
        try:
            ops = json.loads(match.group(1))
        except ValueError:
            continue
        for op in ops:
            if isinstance(op, dict) and isinstance(op.get("text"), str):
                texts.append(op["text"])
    return texts


async def run_daily_pass() -> dict[str, Any]:
    """Run one full pass. Returns a JSON-safe summary for the task result."""
    config = settings.prompt_evolution
    if not config.github_configured:
        logger.info("prompt_evolution_skipped", reason="github_not_configured")
        return {"skipped": True, "reason": "github_not_configured"}

    from src.services.prompt_evolution import deferred_signals, signals
    from src.services.prompt_evolution.github_client import GitHubAppClient
    from src.workers.async_bridge import get_async_db

    now = datetime.now(UTC)
    cutoff = now - timedelta(days=signals.ANALYSIS_WINDOW_DAYS)
    summary: dict[str, Any] = {"window_days": signals.ANALYSIS_WINDOW_DAYS}

    # ── 1. Gather ─────────────────────────────────────────────────────────
    async with get_async_db() as db:
        window = await signals.load_turn_rows(db, cutoff=cutoff)
        report = signals.analyze_turns(window, window_days=signals.ANALYSIS_WINDOW_DAYS)
        report.suggestions = await signals.load_suggestions(db, cutoff=cutoff)
        # Context signals only, and independent of each other — so they get a
        # guard each. Sharing one would let a failure in the first silently
        # take the second down with it, which is how a whole feature goes
        # missing behind a single warning line.
        try:
            report.correction_turns = await deferred_signals.count_correction_turns(
                db, cutoff=cutoff
            )
        except Exception:
            logger.warning("prompt_evolution_correction_count_failed", exc_info=True)
        try:
            report.memory_clusters = await deferred_signals.cluster_user_memories(
                db, cutoff=cutoff
            )
        except Exception:
            logger.warning("prompt_evolution_memory_clusters_failed", exc_info=True)

    # ── 2. Analyze ────────────────────────────────────────────────────────
    nominees = signals.select_nominees(report)
    summary.update(
        turns=report.turn_count,
        error_turns=report.error_turn_count,
        signatures=len(report.tallies),
        bug_candidates=len(nominees.bug_candidates),
        prompt_nominees=len(nominees.prompt_nominees),
        suggestion_clusters=len(nominees.suggestions),
    )

    github = GitHubAppClient(
        client_id=config.github_client_id,
        private_key_pem=config.github_private_key.get_secret_value(),
        repo=TARGET_REPO,
    )
    try:
        # ── 3. File bug candidates ────────────────────────────────────────
        try:
            summary["bugs_filed"] = await _file_bug_candidates(
                github,
                nominees.bug_candidates,
                window_days=signals.ANALYSIS_WINDOW_DAYS,
            )
        except Exception:
            logger.warning("prompt_evolution_bug_filing_failed", exc_info=True)
            # None, not 0: "we could not tell" must not read as "none needed".
            summary["bugs_filed"] = None

        # ── 4. Proposal ───────────────────────────────────────────────────
        try:
            summary["proposal"] = await _propose(github, report, nominees, now=now)
        except Exception:
            logger.warning("prompt_evolution_proposal_failed", exc_info=True)
            summary["proposal"] = {"error": True}
    finally:
        await github.aclose()

    logger.info("prompt_evolution_pass_complete", **summary)
    return summary


async def _file_bug_candidates(
    github: GitHubAppClient,
    candidates: list[SignatureTally],
    *,
    window_days: int,
) -> int:
    """Open one issue per new bug-candidate signature. Idempotent by title."""
    if not candidates:
        return 0
    config = settings.prompt_evolution

    await github.ensure_label(
        BUG_LABEL,
        color="d93f0b",
        description="Auto-filed from Molly turn-telemetry thresholds",
    )
    open_titles = await github.list_open_issue_titles(label=BUG_LABEL)

    enrichment: dict[str, list[dict[str, Any]]] = {}
    read_token = config.logfire_read_token.get_secret_value()
    if read_token:
        from src.services.prompt_evolution.logfire_client import LogfireQueryClient

        logfire = LogfireQueryClient(read_token)
        try:
            for tally in candidates[:MAX_BUG_ISSUES_PER_PASS]:
                if tally.traces:
                    enrichment[tally.key] = await logfire.exception_details(
                        tally.traces
                    )
        finally:
            await logfire.aclose()

    filed = 0
    for tally in candidates[:MAX_BUG_ISSUES_PER_PASS]:
        title = f"[auto] {tally.key} keeps failing in production"
        if any(tally.key in existing for existing in open_titles):
            continue

        lines = [
            f"Molly's telemetry crossed the bug threshold for `{tally.key}`:",
            "",
            f"- **{tally.count}** occurrences in the last {window_days} days",
            f"- **{len(tally.users)}** distinct users, "
            f"**{len(tally.carriers)}** carriers affected",
        ]
        if tally.traces:
            lines.append(
                "- Sample traces (expire with retention): "
                + ", ".join(f"`{t}`" for t in tally.traces)
            )
        details = enrichment.get(tally.key) or []
        if details:
            lines.extend(["", "Exception details captured while traces were live:"])
            for row in details[:5]:
                span = row.get("span_name", "?")
                message = row.get("message") or row.get("otel_status_message") or ""
                lines.append(f"- `{span}`: {str(message)[:300]}")
        lines.extend(
            [
                "",
                "_Filed automatically by the daily prompt-evolution pass; "
                "counts come from turn telemetry, no conversation content "
                "is stored._",
            ]
        )
        await github.create_issue(
            title=title, body="\n".join(lines), labels=[BUG_LABEL]
        )
        filed += 1
    if len(candidates) > MAX_BUG_ISSUES_PER_PASS:
        logger.warning(
            "prompt_evolution_bug_candidates_capped",
            total=len(candidates),
            cap=MAX_BUG_ISSUES_PER_PASS,
        )
    return filed


async def _propose(
    github: GitHubAppClient,
    report: SignalReport,
    nominees: Nominees,
    *,
    now: datetime,
) -> dict[str, Any]:
    """Reflector → curator → fence edit → draft PR. Returns a stage summary."""
    from fleetmule_agents.evolution import (
        apply_ops,
        assert_only_fence_changed,
        dump_ledger,
        grade_bullets,
        load_ledger,
        parse_fence,
        record_ops,
        replace_fence,
    )
    from fleetmule_agents.evolution.ledger import Ledger, all_ids
    from fleetmule_agents.evolution.schemas import AddBullet
    from fleetmule_agents.evolution.stages import run_curator, run_reflector

    from src.services.prompt_evolution.github_client import GitHubError
    from src.services.prompt_evolution.signals import render_nominees_report

    # Guard: one open proposal at a time. Keyed on the bot branch rather than
    # the label so a PR whose labelling call failed still counts as open —
    # otherwise the next pass would force-push over a PR under review.
    open_prs = await github.list_prs_for_branch(head=PROPOSAL_BRANCH, state="open")
    if open_prs:
        return {"skipped": "open_proposal_exists", "pr": open_prs[0].number}

    # Current prompt + ledger from the repo, not from the installed package —
    # proposals must diff against what will actually be released next.
    base_branch = await github.get_default_branch()
    base_sha = await github.get_ref_sha(base_branch)
    prompt_text = await github.get_file_text(PROMPT_PATH, ref=base_branch)
    try:
        ledger = load_ledger(await github.get_file_text(LEDGER_PATH, ref=base_branch))
    except GitHubError:
        # Ledger not on the default branch yet — start empty.
        ledger = Ledger()

    bullets = parse_fence(prompt_text)
    daily_rates = report.daily_rates()
    # Ages are graded against the window that was *requested*: a truncated
    # fetch shortens the rate denominator, and feeding that in here would
    # shrink the stall threshold and condemn healthy bullets.
    grades = grade_bullets(
        ledger,
        daily_rates,
        today=now.date(),
        window_days=report.requested_window_days,
    )
    regressed = [g.id for g in grades if g.disposition == "regressed"]
    if regressed:
        logger.warning("prompt_evolution_bullets_regressed", bullet_ids=regressed)

    needs_attention = any(
        grade.disposition in ("stalled", "regressed") for grade in grades
    )
    if (
        not nominees.prompt_nominees
        and not nominees.suggestions
        and not needs_attention
    ):
        return {"skipped": "no_evidence"}

    # Read before any model is paid for, and at base_sha: the commit the
    # proposal lands on, not whatever the branch has moved to by then.
    curator_context = await _curator_context(github, prompt_text, ref=base_sha)

    # LLM stages need the worker's agents configuration.
    from src.agents_setup import configure_agents, is_agents_configured

    if not is_agents_configured() and not configure_agents():
        logger.warning(
            "prompt_evolution_agents_unconfigured",
            hint="check APP_CHAT_ENABLED / APP_AGENTS_CONFIG on the worker",
        )
        return {"skipped": "agents_not_configured"}

    from fleetmule_agents.core.model_factory import build_model

    # Deliberately NOT written to ``usage_records``, unlike every other LLM
    # call in this repo: that table is tenant-scoped (``carrier_id`` is a
    # non-null FK) and this pass is platform-level work on behalf of no
    # carrier. Booking it against one would inflate that customer's credit
    # usage for analysis they did not ask for. The stages log their token
    # counts instead, so the spend stays observable without being billed.
    model = build_model("domain")

    lessons = await run_reflector(render_nominees_report(report, nominees), model)
    non_global = [lesson for lesson in lessons if lesson.scope != "global"]
    if non_global:
        # Tenant-scoped learning routes to carrier knowledge / user memories,
        # which have their own write paths; here they are only logged.
        logger.info(
            "prompt_evolution_scoped_lessons_deferred",
            count=len(non_global),
            scopes=[lesson.scope for lesson in non_global],
        )

    rejected = rejected_texts_from_bodies(
        [pr.body for pr in await github.list_closed_unmerged_prs(head=PROPOSAL_BRANCH)]
    )

    proposal = await run_curator(
        core_prompt=curator_context,
        bullets=bullets,
        lessons=lessons,
        grades=grades,
        rejected=rejected,
        model=model,
    )
    if not proposal.ops:
        return {"skipped": "curator_no_ops", "lessons": len(lessons)}

    # Mechanical gate: any rule violation discards the whole proposal.
    new_bullets = apply_ops(bullets, proposal.ops, reserved_ids=all_ids(ledger))
    new_prompt = replace_fence(prompt_text, new_bullets)
    assert_only_fence_changed(prompt_text, new_prompt)

    old_ids = {bullet.id for bullet in bullets}
    added_ids = [b.id for b in new_bullets if b.id not in old_ids]
    add_ops = [op for op in proposal.ops if isinstance(op, AddBullet)]
    retired_ids = sorted(old_ids - {bullet.id for bullet in new_bullets})

    # Evidence keys are model-authored twice over: the reflector copies them
    # out of the report, the curator copies them out of the lesson. A key
    # that survives neither hop intact is not a signature, has no rate, and
    # would give the bullet a null baseline — and a bullet with no baseline
    # is ungradeable, so nothing would ever nominate it for review. Keeping
    # only real keys means a fabricated citation costs the pass one bullet's
    # measurability instead of parking it in the fence permanently.
    added: list[tuple[str, list[str], float | None]] = []
    for bullet_id, op in zip(added_ids, add_ops, strict=True):
        evidence = [key for key in op.evidence if key in daily_rates]
        if unknown := [key for key in op.evidence if key not in daily_rates]:
            logger.warning(
                "prompt_evolution_unknown_evidence_keys",
                bullet_id=bullet_id,
                keys=unknown,
                hint="curator cited signatures absent from this window's report",
            )
        baseline = round(sum(daily_rates[key] for key in evidence), 3) or None
        added.append((bullet_id, evidence, baseline))

    new_ledger = record_ops(
        ledger,
        added=added,
        retired=retired_ids,
        today=now.date(),
        origin=f"pass-{now.date().isoformat()}",
    )

    await github.force_branch(PROPOSAL_BRANCH, base_sha)
    ops_desc = ", ".join(op.op for op in proposal.ops)
    await github.commit_files(
        branch=PROPOSAL_BRANCH,
        parent_sha=base_sha,
        message=f"🤖 chore(prompt): evolved-guidance update ({ops_desc})",
        files={PROMPT_PATH: new_prompt, LEDGER_PATH: dump_ledger(new_ledger)},
    )

    await github.ensure_label(
        PROPOSAL_LABEL,
        color="0e8a16",
        description="Automated global-prompt improvement proposal",
    )
    pr_number = await github.create_draft_pr(
        head=PROPOSAL_BRANCH,
        base=base_branch,
        title=f"🤖 Prompt proposal: {len(proposal.ops)} guidance change(s) "
        f"from the last {report.requested_window_days} days",
        body=_pr_body(proposal, report, nominees, grades),
    )
    # Best-effort: the PR is already open and every guard keys on the branch,
    # so a failed labelling costs discoverability, not correctness — and must
    # not turn a successful proposal into a reported failure.
    try:
        await github.add_labels(pr_number, [PROPOSAL_LABEL])
    except Exception:
        logger.warning("prompt_evolution_label_failed", pr=pr_number, exc_info=True)

    return {"pr": pr_number, "ops": len(proposal.ops)}


def _evidence_detail(report: SignalReport, key: str) -> str:
    """Provenance for one evidence key, from whichever lane holds it.

    Suggestion clusters live outside ``tallies``, so looking only there
    would render a suggestion-backed bullet with no evidence at all and
    leave the reviewer no way to see why it was proposed. A key in neither
    lane says so out loud: the curator cited something this window did not
    contain, which is worth a reviewer's suspicion about the whole proposal.
    """
    tally = report.tallies.get(key)
    if tally is not None:
        detail = f"{tally.count}x, {len(tally.users)} users"
        return detail + (f", sample trace `{tally.traces[0]}`" if tally.traces else "")
    for cluster in report.suggestions:
        if cluster.key == key:
            return f"asked {cluster.count}x by {len(cluster.users)} users"
    return "**not found in this window** — recorded without a baseline"


def _pr_body(
    proposal: CuratorProposal,
    report: SignalReport,
    nominees: Nominees,
    grades: list[BulletGrade],
) -> str:
    """Reviewer-facing proposal body, plain language, evidence attached."""
    lines = [
        proposal.summary or "Automated guidance proposal from production signals.",
        "",
        "## Proposed changes",
    ]
    for op in proposal.ops:
        if op.op == "add":
            lines.append(f"- **Add**: {op.text}")
        elif op.op == "amend":
            lines.append(f"- **Rewrite {op.bullet_id}**: {op.text}")
        else:
            lines.append(f"- **Remove {op.bullet_id}**")
        lines.append(f"  - why: {op.rationale}")
        # Only an add carries evidence keys; amend and retire inherit the
        # hypothesis of the bullet they act on.
        if op.op == "add":
            for key in op.evidence:
                lines.append(f"  - evidence: `{key}` — {_evidence_detail(report, key)}")

    lines.extend(
        [
            "",
            "## Signal window",
            f"{report.turn_count} turns analysed over {report.window_days:g} days; "
            f"{report.error_turn_count} had errors; "
            f"{len(nominees.prompt_nominees)} behaviour signatures and "
            f"{len(nominees.suggestions)} user-suggestion clusters crossed "
            "thresholds.",
        ]
    )

    if grades:
        lines.extend(["", "## Existing bullet performance"])
        for grade in grades:
            # A blank baseline is a real state, not missing data: the bullet
            # cites no signal this pass can count, so it has never been
            # measurable. Spelling that out keeps a reviewer from reading a
            # `stalled` grade as "we tried and it failed".
            movement = (
                f"baseline {grade.baseline_daily}/day → {grade.current_daily}/day"
                if grade.baseline_daily
                else "no baseline to measure against"
            )
            lines.append(
                f"- {grade.id}: {grade.disposition} ({movement}, age {grade.age_days}d)"
            )

    lines.extend(
        [
            "",
            "_Drafted by the daily prompt-evolution pass. Only the fenced "
            "machine section of the prompt file changed (CI verifies this); "
            "merging still requires the normal manual release._",
            "",
            "<details><summary>Machine-readable ops</summary>",
            "",
            _ops_block([op.model_dump() for op in proposal.ops]),
            "",
            "</details>",
        ]
    )
    return "\n".join(lines)
