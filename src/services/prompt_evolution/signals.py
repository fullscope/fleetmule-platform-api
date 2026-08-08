"""Deterministic signal analysis over Molly's turn notes.

Every Molly turn writes a small JSON note onto its ``usage_records`` row:
which tools ran (in call order, duplicates kept), which failed with what
sentinel code, and the trace id. This module turns a window of those rows
into *signatures* — countable failure patterns — without a single LLM
call, so thresholds stay cheap, reproducible, and immune to prompt
injection.

Signature namespaces:

- ``<CODE>:<tool>``       — raw tool-error sentinels, verbatim from turn notes
- ``RETRY_LOOP:<tool>``   — same tool re-called after a non-retryable error
- ``DELEGATION_CAP:<agent>`` — same specialist delegated to more than twice
- ``BOUNCE:<a>-><b>``     — delegation to ``b`` and straight back to ``a``
- ``SUGGESTION:<slug>``   — clustered ``propose_global_instruction`` texts

Signals split into three lanes: *bug candidates* (code-shaped, filed as
issues), *prompt nominees* (behaviour-shaped, fed to the reflector), and
*ops* (config/infrastructure, surfaced in the report but never proposed
as prompt edits).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger(__name__)

# ── The analysis window ───────────────────────────────────────────────────────

# Days of telemetry each pass reads. A constant rather than a setting,
# because it cannot be turned on its own: every threshold below is an
# absolute count *within* this window, and the ledger's stall rule is
# ``2 * ANALYSIS_WINDOW_DAYS``. Shrinking it to a day would keep the
# thresholds while cutting the traffic that has to clear them (so nothing
# is ever proposed), make daily rates noisy enough to flip a bullet
# between "improved" and "regressed" on ordinary variation, and declare
# bullets stalled two days after they land — before a manual release could
# even ship them.
#
# Seven days is one whole business cycle, the shortest window that isn't
# skewed by trucking's strong weekday pattern. The pass still runs daily,
# so the window rolls: a signal has to persist to keep clearing its bar.
# If passes report "no evidence" for weeks, the honest lever is the
# thresholds here — a code change with a diff and a review, which is what
# a change to what gets proposed to every carrier deserves.
ANALYSIS_WINDOW_DAYS = 7

# ── Thresholds (occurrences within the window) ────────────────────────────────

# A code-shaped failure becomes a bug candidate only when it is both frequent
# and spread across users — one user's broken workflow is support, not a bug
# sweep.
BUG_MIN_COUNT = 20
BUG_MIN_USERS = 3

# Behaviour-shaped signatures become reflector nominees at a lower bar: they
# are cheap to review and the reflector may still discard them.
NOMINEE_MIN_COUNT = 10
NOMINEE_MIN_USERS = 3

# User-triggered suggestions need independent corroboration, never volume: two
# different humans asking for the same rule beats one asking fifty times.
SUGGESTION_MIN_USERS = 2

# Audit action written by Molly's ``propose_global_instruction`` tool, in
# fleetmule-agents. Nothing but this string joins the two sides, so it is
# named here and pinned by a contract test rather than inlined in the query.
SUGGESTION_ACTION = "agent.prompt_suggestion"

# Hard ceiling on rows one pass materialises. Each row carries a JSON note,
# so this bounds memory for the whole pass — not per carrier, which would
# multiply by a number that grows with every customer signed.
MAX_TURN_ROWS = 200_000

# Floor for the rate denominator when truncation shortens the observed span,
# so a pathological window cannot divide small counts into huge rates.
MIN_OBSERVED_DAYS = 0.25

MAX_SAMPLE_TRACES = 3

# Codes whose one-retry budget the orchestrator prompt allows. A repeat call
# after any OTHER code is a retry-loop violation.
RETRYABLE_CODES = frozenset({"BAD_REQUEST", "VALIDATION"})

# The orchestrator prompt's hard cap on delegations to one sub-agent per turn.
# Kept in sync with the "NEVER call the same delegate_to_X more than 2 times"
# rule the prompt states; a turn exceeding it is a measurable violation.
MAX_DELEGATIONS_PER_AGENT = 2

# Namespaces this module derives from the call sequence rather than reading
# off a sentinel. They describe the SAME turns the raw error signatures do,
# seen through a different lens, so the report keeps them in their own
# section — listed as peers they read as independent corroboration, and the
# reflector would weigh one phenomenon twice.
DERIVED_NAMESPACES = frozenset({"RETRY_LOOP", "DELEGATION_CAP", "BOUNCE"})

# Code-shaped: something in the platform broke.
BUG_LANE_CODES = frozenset({"INTERNAL", "UNKNOWN"})

# Config / infrastructure: real, but not fixable from the prompt, so these
# never become nominees.
#
# The two SUB_AGENT_* entries are the ones worth explaining. They mean a
# model provider was exhausted or out of quota — an outage, not a habit.
# They also spike hardest exactly when they happen, across every user and
# carrier at once, so leaving them in the behaviour lane would let a bad
# afternoon at a provider clear every threshold, crowd out the real
# signals, and ask the reflector to write a prompt rule about the weather.
# The orchestrator prompt already teaches how to degrade on these
# sentinels; what they call for is a page, not a bullet.
#
# SUB_AGENT_TOOL_FAILED deliberately stays out of this set: the prompt
# tells Molly a failure there may be a bad parameter she can rephrase, so
# a cluster of them can genuinely indicate a guidance gap.
OPS_LANE_CODES = frozenset(
    {
        "RATE_LIMITED",
        "NO_BOT_TOKEN",
        "MISSING_DEPS",
        "TELEGRAM_SEND_FAILED",
        "ATTACHMENT_DELIVERY_FAILED",
        "NO_ATTACHMENT_CHANNEL",
        "NO_TELEGRAM_LINK",
        "REDUNDANT_TELEGRAM_SEND",
        "SUB_AGENT_UNAVAILABLE",
        "SUB_AGENT_QUOTA",
    }
)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
_LONG_NUM_RE = re.compile(r"\d{5,}")


def redact(text: str) -> str:
    """Strip obvious PII shapes before text goes anywhere near a model."""
    text = _EMAIL_RE.sub("[email]", text)
    text = _PHONE_RE.sub("[phone]", text)
    return _LONG_NUM_RE.sub("[number]", text)


@dataclass(frozen=True)
class TurnRow:
    """One ``usage_records`` row reduced to what the analysis needs."""

    user_id: int | None
    carrier_id: int
    note: dict[str, Any]
    created_at: datetime


@dataclass(frozen=True)
class TurnWindow:
    """The rows for one window, plus whether the fetch hit its row cap.

    ``truncated`` is carried rather than re-derived from ``len(rows)``:
    rows without a usable turn note are dropped after the SQL ``LIMIT``
    applies, so a full-but-partly-unusable fetch is shorter than the cap
    while still covering less time than was asked for. Inferring the flag
    downstream would miss exactly that case and silently deflate every
    rate computed from it.
    """

    rows: list[TurnRow]
    truncated: bool


@dataclass
class SignatureTally:
    """Aggregate counts for one signature key across the window."""

    key: str
    count: int = 0
    users: set[int] = field(default_factory=set)
    carriers: set[int] = field(default_factory=set)
    traces: list[str] = field(default_factory=list)

    def hit(
        self,
        *,
        n: int,
        user_id: int | None,
        carrier_id: int | None,
        trace: str | None,
    ) -> None:
        self.count += n
        if user_id is not None:
            self.users.add(user_id)
        if carrier_id is not None:
            self.carriers.add(carrier_id)
        if trace and len(self.traces) < MAX_SAMPLE_TRACES:
            self.traces.append(trace)


@dataclass
class SuggestionCluster:
    """One group of near-identical prompt-improvement suggestions."""

    key: str
    representative: str  # redacted
    count: int = 0
    users: set[int] = field(default_factory=set)


@dataclass
class SignalReport:
    """Everything the deterministic stage learned from one window."""

    # Days the rates are divided by: the requested window normally, the
    # span actually covered when the row cap truncated the fetch.
    window_days: float
    # What was asked for. Grading ages bullets against this, never against a
    # truncated span, so truncation cannot make every bullet look stalled.
    #
    # Required, deliberately: the ledger's stall rule is a multiple of this
    # number, so a zero would collapse the threshold and grade every healthy
    # bullet "stalled" — handing the curator a list of rules to retire for
    # no reason. There is no sane default, so there is no default.
    requested_window_days: int
    truncated: bool = False
    turn_count: int = 0
    error_turn_count: int = 0
    tallies: dict[str, SignatureTally] = field(default_factory=dict)
    suggestions: list[SuggestionCluster] = field(default_factory=list)
    # None means the count was not taken (see deferred_signals), which is
    # not the same evidence as zero corrections.
    correction_turns: int | None = None
    memory_clusters: list[str] = field(default_factory=list)  # redacted lines

    def tally(self, key: str) -> SignatureTally:
        if key not in self.tallies:
            self.tallies[key] = SignatureTally(key=key)
        return self.tallies[key]

    def record(self, key: str, row: TurnRow, *, n: int = 1) -> None:
        """Attribute ``n`` occurrences of ``key`` to the turn ``row`` came from."""
        trace = row.note.get("trace")
        self.tally(key).hit(
            n=n,
            user_id=row.user_id,
            carrier_id=row.carrier_id,
            trace=trace if isinstance(trace, str) else None,
        )

    def daily_rates(self) -> dict[str, float]:
        """Signature → mean occurrences/day, the ledger-grading currency.

        This map is the *whole* vocabulary a bullet may cite as evidence: a
        key absent here has no baseline, and a bullet with no baseline can
        never be graded. So every signal the reflector is shown has to
        appear in it, suggestion clusters included — a bullet added because
        users kept asking for a rule is measured by them not having to ask.

        Every cluster is rated, not just the ones that cleared the
        distinct-user threshold. Thresholds decide what is worth *proposing*
        a rule about; grading an existing rule needs the signal wherever it
        currently sits, and dropping a cluster the moment it thins out would
        read as "nobody asks anymore" one window before that is true.

        Two denominators, deliberately. Tallies divide by ``window_days``,
        which shrinks to the span actually covered when the row cap
        truncates the fetch: counting five days of rows and dividing by
        seven would deflate every rate, and these are the same numbers a
        bullet's baseline is later graded against. Suggestions divide by the
        requested window because their query carries no row cap — it always
        covers the full cutoff, whatever the turn-row fetch managed.
        """
        rates = {
            key: round(tally.count / self.window_days, 3)
            for key, tally in self.tallies.items()
        }
        suggestion_days = max(self.requested_window_days, 1)
        for cluster in self.suggestions:
            rates[cluster.key] = round(cluster.count / suggestion_days, 3)
        return rates


def _code_of(key: str) -> str:
    return key.split(":", 1)[0]


async def load_turn_rows(db: AsyncSession, *, cutoff: datetime) -> TurnWindow:
    """Fetch molly turn rows since ``cutoff``, newest first.

    ``usage_records`` has no index on ``created_at`` alone, so filtering by
    time alone would sequential-scan a table that grows with every turn on
    every surface. Constraining ``carrier_id`` to the known carrier list
    lets Postgres drive the existing ``(carrier_id, category, created_at)``
    composite instead — one statement, one round trip, index-bounded.

    The ``LIMIT`` is the real ceiling on this pass's memory: rows carry a
    JSON note each, and without it a busy window could materialise millions.
    Ordering newest-first makes truncation mean "the most recent slice",
    which the caller can still turn into honest rates.
    """
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.usage_record import UsageRecord
    from fleetmule_core.services.usage.constants import CATEGORY_MOLLY_AGENT

    carrier_ids = list((await db.exec(select(Carrier.id))).all())
    if not carrier_ids:
        # `IN ()` is a SQL syntax error on some dialects — and with no
        # carriers there is nothing to analyse anyway.
        return TurnWindow(rows=[], truncated=False)

    stmt = (
        select(
            UsageRecord.user_id,
            UsageRecord.carrier_id,
            UsageRecord.metadata_,
            UsageRecord.created_at,
        )
        .where(
            UsageRecord.carrier_id.in_(carrier_ids),  # type: ignore[attr-defined]
            UsageRecord.category == CATEGORY_MOLLY_AGENT,
            UsageRecord.created_at >= cutoff,
        )
        .order_by(UsageRecord.created_at.desc())  # type: ignore[attr-defined]
        .limit(MAX_TURN_ROWS)
    )
    result = (await db.exec(stmt)).all()
    truncated = len(result) == MAX_TURN_ROWS
    if truncated:
        logger.warning(
            "prompt_evolution_turn_rows_capped",
            cap=MAX_TURN_ROWS,
            oldest_analysed=str(result[-1][3]),
        )

    rows = [
        TurnRow(user_id=user_id, carrier_id=cid, note=meta, created_at=created_at)
        for user_id, cid, meta, created_at in result
        if isinstance(meta, dict)
    ]
    # Rows predating the turn-note write paths carry a NULL note and hold no
    # signal. Counting them would misreport how much evidence the pass
    # actually had to work with.
    if (skipped := len(result) - len(rows)) > 0:
        logger.info("prompt_evolution_rows_without_notes", skipped=skipped)
    return TurnWindow(rows=rows, truncated=truncated)


async def load_suggestions(
    db: AsyncSession, *, cutoff: datetime
) -> list[SuggestionCluster]:
    """Cluster ``propose_global_instruction`` audit rows since cutoff.

    Clustering is deliberately crude — normalised leading tokens — because
    its only job is the *distinct-user* threshold. Text is redacted before
    it can reach the report (and therefore the reflector).
    """
    from fleetmule_core.models.audit_log import AuditLog

    stmt = (
        select(AuditLog.actor_user_id, AuditLog.metadata_)
        .where(
            AuditLog.action == SUGGESTION_ACTION,
            AuditLog.created_at >= cutoff,
        )
        .limit(5_000)
    )
    result = (await db.exec(stmt)).all()

    clusters: dict[str, SuggestionCluster] = {}
    for actor_user_id, meta in result:
        if not isinstance(meta, dict):
            continue
        instruction = redact(str(meta.get("instruction", "")).strip())
        if not instruction:
            continue
        tokens = re.findall(r"[a-z_]+", instruction.lower())
        key = "-".join(sorted(set(tokens[:8]))) or "misc"
        cluster = clusters.setdefault(
            key,
            SuggestionCluster(key=f"SUGGESTION:{key[:60]}", representative=instruction),
        )
        cluster.count += 1
        if actor_user_id is not None:
            cluster.users.add(actor_user_id)
    return list(clusters.values())


def _rate_denominator(window: TurnWindow, *, window_days: int) -> float:
    """Days to divide occurrence counts by.

    A complete fetch is measured against the window that was asked for. A
    truncated one is measured against the span its rows actually cover,
    because the rows the cap cut off are older than the oldest row present
    — they are missing from the fetch, not from the world.
    """
    if not window.truncated or not window.rows:
        return float(window_days)
    newest, oldest = window.rows[0].created_at, window.rows[-1].created_at
    return max((newest - oldest).total_seconds() / 86_400, MIN_OBSERVED_DAYS)


def analyze_turns(window: TurnWindow, *, window_days: int) -> SignalReport:
    """Tally raw sentinel signatures and derive behaviour signatures.

    ``window.rows`` must be newest-first (as ``load_turn_rows`` returns
    them) so a truncated fetch can be measured against the span it covers.

    Synchronous by design despite running in an async caller: this is pure
    CPU over already-fetched rows, and it runs in a Celery worker process
    that handles one task at a time, so there is no other coroutine on that
    loop to starve. Pushing it to a thread would add hand-offs without
    freeing anything.
    """
    report = SignalReport(
        window_days=_rate_denominator(window, window_days=window_days),
        requested_window_days=window_days,
        truncated=window.truncated,
    )
    report.turn_count = len(window.rows)

    for row in window.rows:
        errors = row.note.get("errors")
        tools = row.note.get("tools")
        if not isinstance(errors, dict):
            errors = {}
        if not isinstance(tools, list):
            tools = []
        # Tool names are model-controlled on the unhappy path — an invented
        # one arrives here as whatever the model emitted, including non-str.
        tools = [tool for tool in tools if isinstance(tool, str)]

        if errors or row.note.get("error"):
            report.error_turn_count += 1

        for key, n in errors.items():
            if isinstance(n, int) and isinstance(key, str):
                report.record(key, row, n=n)

        # Behaviour signatures need the call sequence, not just the counts.
        for tool, calls in Counter(tools).items():
            if calls < 2:
                continue
            # A repeat call is only a violation when what came back was not
            # retryable; the prompt grants exactly one retry on the others.
            failed_codes = {_code_of(key) for key in errors if key.endswith(f":{tool}")}
            if failed_codes - RETRYABLE_CODES - {"RETRY"}:
                report.record(f"RETRY_LOOP:{tool}", row)
            if tool.startswith("delegate_to_") and calls > MAX_DELEGATIONS_PER_AGENT:
                report.record(
                    f"DELEGATION_CAP:{tool.removeprefix('delegate_to_')}", row
                )

        delegations = [
            tool.removeprefix("delegate_to_")
            for tool in tools
            if tool.startswith("delegate_to_")
        ]
        # Only a *return* trip counts: A→B→A is indecision, while A→B is the
        # ordinary shape of the cross-domain recipes the prompt teaches
        # (resolve the driver, then fetch their document).
        for first, second, third in zip(
            delegations, delegations[1:], delegations[2:], strict=False
        ):
            if first == third and first != second:
                report.record(f"BOUNCE:{first}->{second}", row)

    return report


@dataclass
class Nominees:
    """Threshold survivors, split by lane."""

    bug_candidates: list[SignatureTally] = field(default_factory=list)
    prompt_nominees: list[SignatureTally] = field(default_factory=list)
    ops_notes: list[SignatureTally] = field(default_factory=list)
    suggestions: list[SuggestionCluster] = field(default_factory=list)


def select_nominees(report: SignalReport) -> Nominees:
    """Apply the lane rules and thresholds to a report's tallies."""
    nominees = Nominees()
    for tally in sorted(report.tallies.values(), key=lambda t: t.count, reverse=True):
        code = _code_of(tally.key)
        if code in BUG_LANE_CODES:
            if tally.count >= BUG_MIN_COUNT and len(tally.users) >= BUG_MIN_USERS:
                nominees.bug_candidates.append(tally)
        elif code in OPS_LANE_CODES:
            if tally.count >= NOMINEE_MIN_COUNT:
                nominees.ops_notes.append(tally)
        else:
            # Behaviour lane: derived signatures plus the remaining sentinel
            # codes (NOT_FOUND, PERMISSION_DENIED, VALIDATION, CONFLICT, …)
            # whose fix is usually better guidance, not code.
            if (
                tally.count >= NOMINEE_MIN_COUNT
                and len(tally.users) >= NOMINEE_MIN_USERS
            ):
                nominees.prompt_nominees.append(tally)

    nominees.suggestions = [
        cluster
        for cluster in report.suggestions
        if len(cluster.users) >= SUGGESTION_MIN_USERS
    ]
    return nominees


def render_nominees_report(report: SignalReport, nominees: Nominees) -> str:
    """Render the reflector's input. Everything in it is already redacted."""

    span = f"{report.window_days:g}"

    def _tally_lines(tallies: list[SignatureTally]) -> str:
        return (
            "\n".join(
                f"- {t.key}: {t.count}x over {span}d, "
                f"{len(t.users)} users, {len(t.carriers)} carriers"
                for t in tallies
            )
            or "(none)"
        )

    truncation_note = (
        " Row cap reached, so this covers only the most recent "
        f"{span} days of the requested {report.requested_window_days}."
        if report.truncated
        else ""
    )
    sections = [
        f"# Molly signal report — last {report.requested_window_days} days",
        f"Turns analysed: {report.turn_count}; turns with errors: "
        f"{report.error_turn_count}.{truncation_note}",
        "# Tool errors over threshold",
        _tally_lines(
            [
                t
                for t in nominees.prompt_nominees
                if _code_of(t.key) not in DERIVED_NAMESPACES
            ]
        ),
        "# Behaviour patterns over threshold",
        "These are counted from the call sequence of the SAME turns listed "
        "above — a retry loop on a tool that errored appears in both "
        "sections. Treat them as one phenomenon seen twice, not as two "
        "independent findings.",
        _tally_lines(
            [
                t
                for t in nominees.prompt_nominees
                if _code_of(t.key) in DERIVED_NAMESPACES
            ]
        ),
        "# User-suggested instructions (independent users, text redacted)",
        # Keyed like every other line here on purpose: these keys are what a
        # lesson cites as evidence, and a signal shown without its key can
        # only be cited by inventing one.
        "\n".join(
            f"- {c.key}: {c.count}x over {report.requested_window_days}d, "
            f"{len(c.users)} users — {c.representative}"
            for c in nominees.suggestions
        )
        or "(none)",
        "# Context: correction-shaped user turns in window",
        (
            f"{report.correction_turns} turns where a user re-corrected Molly."
            if report.correction_turns is not None
            else "(not measured this pass)"
        ),
        "# Context: cross-user memory clusters (redacted)",
        "\n".join(f"- {line}" for line in report.memory_clusters) or "(none)",
        "# Context: ops-lane signatures (config/infra — not prompt-fixable)",
        _tally_lines(nominees.ops_notes),
    ]
    return "\n\n".join(sections)
