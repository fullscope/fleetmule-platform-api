"""Molly Autopilot — the executing half of the decision engine.

The policy half (taxonomy, tiering, the promotion ladder, per-carrier config)
lives in ``fleetmule_core.services.autopilot`` so it stays free of HTTP, LLM and
Celery concerns and can be reasoned about on its own. This package is what
actually reads messages and creates records:

``classifier``      — the LLM call: category, subtype, confidence, extraction.
                      Pure; no DB, no side effects.
``triage_service``  — the orchestrator every inbound message flows through, and
                      the recorder for human triage actions.
``claim_autopilot`` — the end-to-end claims workflow (PRD §9): materialize,
                      continue a thread, task + deadline, escalate, prepare a
                      resolution for a human to confirm.
``claim_sla``       — the beat sweep that catches claims going quiet as their
                      deadline approaches.
``escalation``      — out-of-band alerting for Tier B deadlines and rule
                      lifecycle changes.
``attachments``     — pulls a message's files onto the incident it opened.
``undo``            — reverses an autopilot action and records the override that
                      can demote its rule.

Modules import downward only (``triage_service`` → ``claim_autopilot`` →
``escalation``/``attachments``); shared helpers live here at the package root
rather than inside whichever module happened to need them first.
"""
