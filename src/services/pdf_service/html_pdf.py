"""Pure-Python HTML-to-PDF conversion using xhtml2pdf (no native dependencies)."""

import asyncio
from io import BytesIO

import structlog

logger = structlog.get_logger()


async def generate_pdf_from_html(html: str) -> bytes:
    """Convert HTML string to PDF bytes using xhtml2pdf.

    Unlike WeasyPrint, xhtml2pdf is pure Python and does not require
    native GTK/Pango libraries. Runs the blocking conversion in an
    executor to avoid blocking the event loop.
    """
    from xhtml2pdf import pisa

    def _render() -> bytes:
        buffer = BytesIO()
        result = pisa.CreatePDF(html, dest=buffer)
        if result.err:
            logger.warning("xhtml2pdf_conversion_warnings", error_count=result.err)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    pdf_bytes = await asyncio.get_event_loop().run_in_executor(None, _render)
    logger.info("html_to_pdf_generated", size_bytes=len(pdf_bytes))
    return pdf_bytes
