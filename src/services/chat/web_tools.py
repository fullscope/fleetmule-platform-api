# TODO: TKT-015 wires this up.
#
# This module will contain web-surface tools for the fleetmule-web AI dashboard
# orchestrator. These are the web equivalents of what telegram_tools.py provides
# for the Telegram bot surface.
#
# Expected surface tools (to be implemented in TKT-015):
#   - suggest_actions(labels: list[str]) -> str
#   - stream_document_download_url(download_url: str, filename: str) -> str
#   - upload_file_from_web(file_data: bytes, ...) -> str
#
# Usage (once implemented):
#   from fleetmule_agents.orchestrator import build_orchestrator
#   from src.services.chat.web_tools import suggest_actions, stream_document_download_url
#
#   orchestrator, sub_agents = build_orchestrator(
#       mcp_server,
#       surface_tools=[suggest_actions, stream_document_download_url],
#       surface="web",
#   )
