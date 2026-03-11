"""Mixin for generating PDFs by overlaying field values onto a base PDF."""

import base64
from io import BytesIO
from pathlib import Path

import structlog
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas

from .base import PDFBase

logger = structlog.get_logger(__name__)

_ASSETS_DIR = Path(__file__).parent / "assets"

# Truthy string values for checkbox normalization
_CHECKBOX_TRUTHY: frozenset[str | bool] = frozenset(
    {True, "true", "True", "1", "yes", "Yes", "[X]", "on", "checked"}
)


class OverlayPDFMixin(PDFBase):
    """Mixin for generating PDFs by overlaying field values onto base PDFs.

    Stamps text fields, checkboxes, and signature images onto a pre-existing
    base PDF at precise (x, y) coordinates specified in an overlay_config dict.

    The coordinate system follows the PDF convention: (0, 0) is the bottom-left
    corner of the page and y increases upward.
    """

    def generate_overlay_pdf(
        self,
        overlay_config: dict,
        field_values: dict,
        base_pdf_bytes: bytes | None = None,
    ) -> bytes:
        """Generate a PDF by stamping field values onto a base PDF.

        When ``base_pdf_bytes`` is provided the base PDF is loaded directly
        from those bytes (e.g. downloaded from S3), skipping the local assets
        directory lookup entirely.  When it is ``None`` the method falls back
        to loading the file named in ``overlay_config["base_pdf_asset"]`` from
        the local ``assets/`` directory.

        Creates transparent ReportLab overlay pages for each page that has at
        least one field/checkbox/signature value, merges the overlays onto the
        corresponding base pages, and returns the final PDF as bytes.

        Args:
            overlay_config: JSON config with the following keys:
                - ``base_pdf_asset`` (str): filename of the base PDF in the
                  assets directory (e.g. ``"fw9-blank.pdf"``).  Required when
                  ``base_pdf_bytes`` is ``None``; ignored otherwise.
                - ``page_count`` (int, optional): expected page count for
                  validation purposes only.
                - ``fields`` (dict): mapping of field_id -> field config with
                  ``page``, ``x``, ``y``, ``font_size``, optional ``font``
                  and ``max_width``.
                - ``checkboxes`` (dict): mapping of field_id -> checkbox config
                  with ``page``, ``x``, ``y``, ``size``, optional
                  ``check_char``.
                - ``signatures`` (dict): mapping of field_id -> signature config
                  with ``page``, ``x``, ``y``, ``width``, ``height``.
            field_values: Mapping of field_id -> value supplied by the signer.
                Checkbox values are truthy-normalised; signature values must be
                base64-encoded image data (with or without a data-URI prefix).
            base_pdf_bytes: Raw bytes of the base PDF.  When supplied the local
                assets directory is not consulted and ``base_pdf_asset`` in
                ``overlay_config`` is ignored.  Defaults to ``None``.

        Returns:
            PDF bytes with all field values stamped on the base PDF.

        Raises:
            FileNotFoundError: If ``base_pdf_bytes`` is ``None`` and the base
                PDF asset cannot be found in the assets directory.
            ValueError: If ``base_pdf_bytes`` is ``None`` and
                ``overlay_config`` is missing the ``base_pdf_asset`` key or
                the value is empty.
        """
        if base_pdf_bytes is not None:
            base_reader = PdfReader(BytesIO(base_pdf_bytes))
            logger.debug(
                "generating_overlay_pdf",
                base_pdf="<s3_bytes>",
                field_count=len(overlay_config.get("fields", {})),
                checkbox_count=len(overlay_config.get("checkboxes", {})),
                signature_count=len(overlay_config.get("signatures", {})),
            )
        else:
            base_pdf_name: str = overlay_config.get("base_pdf_asset", "")
            if not base_pdf_name:
                raise ValueError(
                    "overlay_config must contain a non-empty 'base_pdf_asset' key "
                    "or base_pdf_bytes must be provided."
                )

            base_pdf_path = (_ASSETS_DIR / base_pdf_name).resolve()
            if not base_pdf_path.is_relative_to(_ASSETS_DIR.resolve()):
                raise ValueError(
                    "Invalid base_pdf_asset: path escapes assets directory"
                )
            if not base_pdf_path.exists():
                raise FileNotFoundError(
                    f"Base PDF asset not found in assets directory: {base_pdf_name}"
                )

            logger.debug(
                "generating_overlay_pdf",
                base_pdf=base_pdf_name,
                field_count=len(overlay_config.get("fields", {})),
                checkbox_count=len(overlay_config.get("checkboxes", {})),
                signature_count=len(overlay_config.get("signatures", {})),
            )

            base_reader = PdfReader(base_pdf_path)
        page_count = len(base_reader.pages)

        # Build transparent overlays for each page that has at least one value
        overlays: dict[int, BytesIO] = self._create_overlay_pages(
            overlay_config, field_values, page_count
        )

        # Merge overlays onto base pages
        writer = PdfWriter()
        for page_idx in range(page_count):
            base_page = base_reader.pages[page_idx]
            if page_idx in overlays:
                overlay_reader = PdfReader(overlays[page_idx])
                if len(overlay_reader.pages) > 0:
                    overlay_page = overlay_reader.pages[0]
                    base_page.merge_page(overlay_page)
            writer.add_page(base_page)

        output = BytesIO()
        writer.write(output)
        result = output.getvalue()
        output.close()

        # Clean up overlay buffers
        for buf in overlays.values():
            buf.close()

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _create_overlay_pages(
        self,
        overlay_config: dict,
        field_values: dict,
        page_count: int,
    ) -> dict[int, BytesIO]:
        """Create a transparent ReportLab overlay PDF for each page that has content.

        Only pages that contain at least one field, checkbox, or signature with
        a non-empty value are included in the returned mapping.

        Args:
            overlay_config: Overlay config dict (see ``generate_overlay_pdf``).
            field_values: Mapping of field_id -> signer-supplied value.
            page_count: Total number of pages in the base PDF (used to filter
                out config entries that reference out-of-range pages).

        Returns:
            Dict mapping page index (0-based) to a ``BytesIO`` containing the
            single-page overlay PDF.  Callers are responsible for closing the
            buffers when done.
        """
        # Determine which pages need overlays
        pages_needed: set[int] = set()
        for _field_id, cfg in overlay_config.get("fields", {}).items():
            page_idx = cfg.get("page", 0)
            if 0 <= page_idx < page_count:
                pages_needed.add(page_idx)
        for _field_id, cfg in overlay_config.get("checkboxes", {}).items():
            page_idx = cfg.get("page", 0)
            if 0 <= page_idx < page_count:
                pages_needed.add(page_idx)
        for _field_id, cfg in overlay_config.get("signatures", {}).items():
            page_idx = cfg.get("page", 0)
            if 0 <= page_idx < page_count:
                pages_needed.add(page_idx)

        overlays: dict[int, BytesIO] = {}

        for page_idx in pages_needed:
            buf = BytesIO()
            c = rl_canvas.Canvas(buf, pagesize=letter)

            self._draw_text_fields(c, overlay_config, field_values, page_idx)
            self._draw_checkboxes(c, overlay_config, field_values, page_idx)
            self._draw_signatures(c, overlay_config, field_values, page_idx)

            c.showPage()
            c.save()
            buf.seek(0)
            overlays[page_idx] = buf

        return overlays

    def _draw_text_fields(
        self,
        c: rl_canvas.Canvas,
        overlay_config: dict,
        field_values: dict,
        page_idx: int,
    ) -> None:
        """Draw text field values onto the canvas for the given page.

        Applies optional ``max_width`` truncation: characters are trimmed from
        the right until the rendered string fits within the allowed width.

        Args:
            c: Active ReportLab canvas for the current overlay page.
            overlay_config: Full overlay config dict.
            field_values: Signer-supplied field values.
            page_idx: Zero-based page index being rendered.
        """
        for field_id, cfg in overlay_config.get("fields", {}).items():
            if cfg.get("page", 0) != page_idx:
                continue

            raw_value = field_values.get(field_id, "")
            if raw_value is None:
                continue
            value = str(raw_value).strip()
            if not value:
                continue

            font_name: str = cfg.get("font", "Helvetica")
            font_size: float = float(cfg.get("font_size", 10))
            x: float = float(cfg.get("x", 0))
            y: float = float(cfg.get("y", 0))
            max_width: float | None = cfg.get("max_width")

            c.setFont(font_name, font_size)

            # Optional character spacing — useful for digit boxes (SSN, EIN)
            # where each character must land in its own cell.
            char_spacing: float = float(cfg.get("char_spacing", 0))

            # max_lines > 1 enables word-wrap; line_height controls spacing
            max_lines: int = int(cfg.get("max_lines", 1))
            line_height: float = float(cfg.get("line_height", font_size + 2))

            if max_width is not None:
                max_width = float(max_width)

                if max_lines > 1:
                    # Word-wrap into multiple lines
                    lines = self._wrap_text(
                        c, value, font_name, font_size, max_width, max_lines
                    )
                    for i, line in enumerate(lines):
                        c.drawString(x, y - i * line_height, line)
                    continue

                # Single line — trim trailing characters until text fits
                while (
                    len(value) > 1
                    and c.stringWidth(value, font_name, font_size) > max_width
                ):
                    value = value[:-1]

            if char_spacing:
                # Use a text object for character spacing control
                text_obj = c.beginText(x, y)
                text_obj.setFont(font_name, font_size)
                text_obj.setCharSpace(char_spacing)
                text_obj.textLine(value)
                c.drawText(text_obj)
            else:
                c.drawString(x, y, value)

    @staticmethod
    def _wrap_text(
        c: rl_canvas.Canvas,
        text: str,
        font_name: str,
        font_size: float,
        max_width: float,
        max_lines: int,
    ) -> list[str]:
        """Word-wrap *text* into at most *max_lines* lines that fit *max_width*.

        Splits on whitespace boundaries.  If the last line still overflows it
        is character-trimmed to fit.
        """
        words = text.split()
        lines: list[str] = []
        current = ""

        for word in words:
            test = f"{current} {word}".strip()
            if c.stringWidth(test, font_name, font_size) <= max_width:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word
                if len(lines) >= max_lines:
                    break

        if current and len(lines) < max_lines:
            lines.append(current)

        # Trim the last line if it still overflows
        if lines:
            last = lines[-1]
            while (
                len(last) > 1 and c.stringWidth(last, font_name, font_size) > max_width
            ):
                last = last[:-1]
            lines[-1] = last

        return lines[:max_lines]

    def _draw_checkboxes(
        self,
        c: rl_canvas.Canvas,
        overlay_config: dict,
        field_values: dict,
        page_idx: int,
    ) -> None:
        """Draw checkbox marks onto the canvas for the given page.

        A checkbox is drawn only when its value is truthy (see
        ``_CHECKBOX_TRUTHY`` for the full set of accepted truthy values).

        Args:
            c: Active ReportLab canvas for the current overlay page.
            overlay_config: Full overlay config dict.
            field_values: Signer-supplied field values.
            page_idx: Zero-based page index being rendered.
        """
        for field_id, cfg in overlay_config.get("checkboxes", {}).items():
            if cfg.get("page", 0) != page_idx:
                continue

            raw_value = field_values.get(field_id, False)
            is_checked = raw_value in _CHECKBOX_TRUTHY

            if not is_checked:
                continue

            x: float = float(cfg.get("x", 0))
            y: float = float(cfg.get("y", 0))
            # Accept either "size" or "font_size" for backwards-compat
            size: float = float(cfg.get("size", cfg.get("font_size", 10)))
            check_char: str = cfg.get("check_char", "X")

            c.setFont("Helvetica-Bold", size)
            c.drawString(x, y, check_char)

    def _draw_signatures(
        self,
        c: rl_canvas.Canvas,
        overlay_config: dict,
        field_values: dict,
        page_idx: int,
    ) -> None:
        """Draw signature images onto the canvas for the given page.

        Accepts base64-encoded image data either as a bare base64 string or in
        data-URI format (``data:<mime>;base64,<data>``).  Invalid or
        undecodable signature data is silently skipped and a warning is logged.

        Args:
            c: Active ReportLab canvas for the current overlay page.
            overlay_config: Full overlay config dict.
            field_values: Signer-supplied field values.
            page_idx: Zero-based page index being rendered.
        """
        for field_id, cfg in overlay_config.get("signatures", {}).items():
            if cfg.get("page", 0) != page_idx:
                continue

            sig_data = field_values.get(field_id, "")
            if not sig_data or not isinstance(sig_data, str):
                continue

            try:
                b64_str = sig_data.strip()
                # Strip data-URI prefix if present (e.g. "data:image/png;base64,...")
                if "," in b64_str:
                    b64_str = b64_str.split(",", 1)[1]

                img_bytes = base64.b64decode(b64_str)
                img_buf = BytesIO(img_bytes)
                img_reader = ImageReader(img_buf)

                x: float = float(cfg.get("x", 0))
                y: float = float(cfg.get("y", 0))
                width: float = float(cfg.get("width", 150))
                height: float = float(cfg.get("height", 50))

                c.drawImage(
                    img_reader,
                    x,
                    y,
                    width=width,
                    height=height,
                    preserveAspectRatio=True,
                    anchor="sw",
                    mask="auto",
                )
            except Exception as exc:
                logger.warning(
                    "overlay_pdf_signature_skipped",
                    field_id=field_id,
                    reason=str(exc) or "invalid or undecodable signature data",
                )
