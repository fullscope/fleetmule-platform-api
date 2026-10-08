"""Hourly cleanup of files MCP clients staged and never filed.

A staged upload is released as soon as a tool call using it succeeds
(``src/mcp/file_bridge.py``). What is left — a link nobody filed, a failed call
nobody retried, a release that itself failed — is deleted here once no link
can reach it.
"""

from __future__ import annotations

from fleetmule_core.integrations.s3 import get_s3_service

from src.mcp.file_bridge import sweep_staged_uploads
from src.workers.celery_app import app


@app.task(name="src.workers.tasks.mcp_uploads.sweep_mcp_uploads")
def sweep_mcp_uploads() -> int:
    """Delete staged uploads past their link's lifetime; returns the count."""
    s3 = get_s3_service()
    return sweep_staged_uploads(s3.s3_client, s3.bucket_name)
