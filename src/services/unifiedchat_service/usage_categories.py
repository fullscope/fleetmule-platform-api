"""UnifiedChat usage category & source constants.

These live in platform-api (not fleetmule-core) because they describe
billing semantics specific to the platform API surface — fleetmule-core
only needs to know that ``UsageRecord.category`` is an opaque VARCHAR.

Counts use row-count aggregation; the duration-based ``uc_call_*``
categories store seconds in the ``credits`` column (see ``usage_tracking``).
"""

from __future__ import annotations

CATEGORY_UC_EMAIL_INCOMING: str = "uc_email_incoming"
CATEGORY_UC_EMAIL_OUTGOING: str = "uc_email_outgoing"
CATEGORY_UC_SMS_INCOMING: str = "uc_sms_incoming"
CATEGORY_UC_SMS_OUTGOING: str = "uc_sms_outgoing"
CATEGORY_UC_CALL_INCOMING: str = "uc_call_incoming"  # credits = seconds
CATEGORY_UC_CALL_OUTGOING: str = "uc_call_outgoing"  # credits = seconds
CATEGORY_UC_CALL_TRANSCRIPTION: str = "uc_call_transcription"  # credits = seconds
CATEGORY_UC_CALL_SUMMARY: str = "uc_call_summary"  # credits = token-weighted
# Single combined conversation-analysis call (summary + task creation): one
# Gemini request, so one token-weighted usage record per run.
CATEGORY_UC_CONVERSATION_ANALYSIS: str = "uc_conversation_analysis"  # token-weighted
# Per-message autopilot triage (classification + extraction): one Gemini request
# per inbound message, so one token-weighted usage record per message.
CATEGORY_UC_AUTOPILOT_TRIAGE: str = "uc_autopilot_triage"  # token-weighted

UC_CATEGORIES: tuple[str, ...] = (
    CATEGORY_UC_EMAIL_INCOMING,
    CATEGORY_UC_EMAIL_OUTGOING,
    CATEGORY_UC_SMS_INCOMING,
    CATEGORY_UC_SMS_OUTGOING,
    CATEGORY_UC_CALL_INCOMING,
    CATEGORY_UC_CALL_OUTGOING,
    CATEGORY_UC_CALL_TRANSCRIPTION,
    CATEGORY_UC_CALL_SUMMARY,
    CATEGORY_UC_CONVERSATION_ANALYSIS,
    CATEGORY_UC_AUTOPILOT_TRIAGE,
)

# Source string written on every UnifiedChat usage record. Stored in
# ``UsageRecord.source`` so per-source breakdowns can distinguish UC traffic
# from other usage origins (e.g. ``web_chat``, ``telegram``).
SOURCE_UC: str = "unifiedchat"


__all__ = [
    "CATEGORY_UC_AUTOPILOT_TRIAGE",
    "CATEGORY_UC_CALL_INCOMING",
    "CATEGORY_UC_CALL_OUTGOING",
    "CATEGORY_UC_CALL_SUMMARY",
    "CATEGORY_UC_CALL_TRANSCRIPTION",
    "CATEGORY_UC_CONVERSATION_ANALYSIS",
    "CATEGORY_UC_EMAIL_INCOMING",
    "CATEGORY_UC_EMAIL_OUTGOING",
    "CATEGORY_UC_SMS_INCOMING",
    "CATEGORY_UC_SMS_OUTGOING",
    "SOURCE_UC",
    "UC_CATEGORIES",
]
