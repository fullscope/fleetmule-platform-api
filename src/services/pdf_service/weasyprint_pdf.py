"""Mixin for generating PDFs from HTML+CSS using WeasyPrint."""

import os
import sys

import structlog

from .base import PDFBase

logger = structlog.get_logger(__name__)

# On Windows, Python 3.8+ requires os.add_dll_directory() for native DLL loading.
# MSYS2 installs GTK3/Pango libs to C:\tools\msys64\mingw64\bin (via choco install msys2).
_MSYS2_DLL_DIR = r"C:\tools\msys64\mingw64\bin"
if (
    sys.platform == "win32"
    and hasattr(os, "add_dll_directory")
    and os.path.isdir(_MSYS2_DLL_DIR)
):
    os.add_dll_directory(_MSYS2_DLL_DIR)


class WeasyPrintPDFMixin(PDFBase):
    """Mixin for rendering eSign templates via WeasyPrint.

    Used for complex layouts (government forms, multi-column documents) where
    the ReportLab html_to_flowables pipeline is insufficient. The template's
    content_html should be a complete HTML document with embedded CSS.
    """

    def generate_weasyprint_pdf(self, compiled_html: str) -> bytes:
        """Render compiled HTML to PDF via WeasyPrint.

        Args:
            compiled_html: Complete HTML document string with all {{field}}
                placeholders already replaced with values.

        Returns:
            PDF as bytes.

        Raises:
            RuntimeError: If WeasyPrint native libraries (Pango/GObject) are
                not installed or write_pdf() returns None.
        """
        try:
            from weasyprint import HTML
        except OSError as exc:
            logger.error(
                "weasyprint_native_libs_missing",
                error=str(exc),
            )
            raise RuntimeError(
                "WeasyPrint requires native GTK3/Pango/GObject libraries. "
                "See https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#installation"
            ) from exc

        logger.debug("generating_weasyprint_pdf", html_length=len(compiled_html))

        html_doc = HTML(string=compiled_html)
        pdf_bytes: bytes | None = html_doc.write_pdf()

        if pdf_bytes is None:
            raise RuntimeError("WeasyPrint write_pdf() returned None")

        logger.info("weasyprint_pdf_generated", size_bytes=len(pdf_bytes))
        return pdf_bytes
