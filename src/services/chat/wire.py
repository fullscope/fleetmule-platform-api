"""Web chat wire and storage vocabulary that needs no agents import.

``routes/chat.py`` imports this when the API starts. Everything that pulls in
``fleetmule_agents`` (and pydantic-ai) stays lazy behind the streaming endpoint,
so a broken agents install answers that endpoint with 503 instead of stopping
the whole API from booting.
"""

from __future__ import annotations

#: ``kind`` of an approval card stored in ``ChatMessage.attachments`` beside the
#: files a turn handed over; the history endpoint returns the kinds apart.
ACTION_CARD_KIND = "agent_action"
#: ``kind`` of the suggested-actions entry older rows carry in ``attachments``.
#: No longer written; reads skip it so those rows keep loading.
LEGACY_SUGGESTED_ACTIONS_KIND = "suggested_actions"
#: ``kind`` of the entry that names the run that wrote an assistant row
#: (``{"kind": "turn", "run_id": ...}``). History matches the turn's own reply to
#: its snapshot by this id; never returned to the client. Same value as core's
#: ``chat_service.TURN_ENTRY_KIND``.
TURN_ENTRY_KIND = "turn"
#: ``kind`` of a carrier switch stored on the assistant row
#: (``{"kind": "carrier_switch", "id": int, "name": str}``), one per switch in
#: the turn, in order; the history endpoint returns them as ``carrier_switches``.
CARRIER_SWITCH_KIND = "carrier_switch"
#: ``kind`` of a guide card stored on the assistant row
#: (``{"kind": "guide", **data-guide payload}``); returned as ``guides``.
GUIDE_KIND = "guide"
