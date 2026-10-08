"""Re-run a carrier's compliance alerts after something they depend on moved."""

import structlog

logger = structlog.get_logger(__name__)


def dispatch_compliance_rescan(client_id: int) -> None:
    """Opportunistically dispatch a background compliance alert rescan.

    Document create/upload/update/delete all change whether a required
    document is present/expiring, but nothing was previously re-running
    ``generate_client_alerts`` after these events. That left stale "missing
    document" / expiry alerts active indefinitely for documents that were
    since uploaded or deleted — the alert set only got refreshed by an
    unrelated trigger (a CDL/compliance-field driver edit) or a manual
    "Generate Alerts" click (SUP-94 / SUP-55 / SUP-117).

    Wrapped in try/except so a Redis outage never turns a successful
    document operation into a 500 — the next scan (manual or triggered by
    some other event) will catch up.
    """
    try:
        from src.workers.tasks.driver_post_save import run_compliance_scan

        run_compliance_scan.delay(client_id)
    except Exception:
        logger.warning(
            "compliance_rescan_dispatch_failed",
            client_id=client_id,
            exc_info=True,
        )
