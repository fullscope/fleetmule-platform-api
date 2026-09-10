"""Link manually-uploaded MVR/PSP report documents to their driver's score.

When a screening report is ordered through the platform, the ordered flow
sets the driver's ``mvr_report_document_id``/``psp_report_document_id`` FK
and dispatches the AI screening review that computes the driver's MVR/PSP
score. Nothing did the equivalent when a user instead manually uploaded the
report PDF straight to the driver's Documents tab — the document was
extracted (or not, if AI extraction wasn't requested) but never linked back
to the driver, so the score stayed null (ENG-444).

This module is the single call site every document-extraction path (direct
upload with ``use_ai``, the manual "Extract" endpoint, and the daily
``document_ai_backfill`` automation) invokes right after a successful
extraction to close that gap.

IMPORTANT — ``send_notification`` must stay ``False`` here (regression:
ENG-444, fixed 2026-08). This function runs for *any* document extraction,
including re-analysis of documents that were never ordered as a screening
(e.g. old PDFs the daily ``document_ai_backfill`` job reprocesses). There is
no guarantee a real screening order (a ``candidate_activities`` row /
``drivers.psp_ordered_at``/``mvr_ordered_at``) exists for the driver at this
call site. Passing ``send_notification=True`` here previously caused
"PSP/MVR Complete" Telegram+email notifications to fire for screenings
nobody ordered. Only the genuine order/webhook dispatch sites
(``candidates.run_psp``, ``webhooks.py`` provider callbacks,
``clearinghouse_consent_poll.py``) know a real order/consent exists and are
allowed to pass ``send_notification=True``. Do not "fix" this back without
re-reading ENG-444.

De-dupe: the review is dispatched with ``source="document"`` so the frontend
can label it as coming from an uploaded report rather than an ordered one.
Before dispatching, the existing review for the resolved step (if any) is
checked — when it already carries ``document_id == document.id`` the review
is skipped (logged as ``screening_document_review_already_present``) rather
than re-dispatched, so the same document doesn't produce a duplicate AI
review/usage charge when it is re-extracted later (e.g. the daily
``document_ai_backfill`` sweep re-processing a document that was already
reviewed via an earlier upload). Pass ``force=True`` to bypass the de-dupe
and always re-dispatch — used by the manual "Extract Data" endpoint, where a
user explicitly asked for a fresh re-analysis.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.document import EntityDocument
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger(__name__)


async def link_and_dispatch_screening_review(
    db: AsyncSession, document: EntityDocument, *, force: bool = False
) -> None:
    """Detect an MVR/PSP report and run the same AI screening review the
    ordered (webhook) flow runs, so the driver's MVR/PSP score gets
    populated from a manually uploaded report the same way it would from
    an ordered one.

    De-duped by default: when the driver's existing review for the resolved
    step already covers this exact ``document.id``, the dispatch is skipped.
    Pass ``force=True`` to always re-dispatch regardless of the existing
    review (see module docstring).

    Best-effort — never raises; a failure here must not fail whatever
    extraction call triggered it.
    """
    try:
        from fleetmule_core.services.docs.documents import link_screening_document

        step_id = await link_screening_document(db, document)
        if step_id is None:
            return

        from fleetmule_core.models.driver import Driver

        # No extra tenant check needed here: link_screening_document only
        # returns a non-None step_id after confirming
        # driver.client_id == document.client_id, so document.entity_id is
        # already proven to be a driver belonging to this document's tenant.
        driver = await Driver.find(db, document.entity_id)
        existing = (
            (driver.ai_screening_reviews or {}).get(step_id) if driver else None
        ) or {}
        if not force and existing.get("document_id") == document.id:
            logger.info(
                "screening_document_review_already_present",
                document_id=document.id,
                driver_id=document.entity_id,
                step_id=step_id,
            )
            return

        from src.workers.tasks.screening_ai_review import run_screening_ai_review

        run_screening_ai_review.delay(
            driver_id=document.entity_id,
            screening_type=step_id,
            # Do NOT flip to True: this path runs for any document
            # extraction/re-analysis, not just genuine screening orders. See
            # module docstring (ENG-444) for why.
            send_notification=False,
            document_id=document.id,
            source="document",
        )
    except Exception:
        logger.warning(
            "screening_document_link_dispatch_failed",
            document_id=document.id,
            exc_info=True,
        )
