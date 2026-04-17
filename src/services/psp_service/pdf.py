"""PSP PDF builder.

Renders an FMCSA Pre-Employment Screening Program (PSP) JSON response as a
human-readable PDF.

PDF generation strategy:
  1. WeasyPrint (preferred, high-fidelity CSS layout) — requires native GTK3/
     Pango/GObject libraries.  Available on Linux/CI via the system packages;
     may fail on macOS/Windows if the native libs are absent.
  2. xhtml2pdf (fallback, pure-Python) — used automatically when WeasyPrint's
     native libraries cannot be loaded.  Output is less polished but fully
     functional.

The caller never needs to know which renderer was used; both return identical
``bytes`` starting with ``b"%PDF"``.

Note for local Windows development:
    WeasyPrint needs ``C:\\tools\\msys64\\mingw64\\bin`` on the DLL search path.
    If that directory does not exist the import will raise ``OSError`` and the
    fallback kicks in automatically.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, date, datetime
from io import BytesIO

import jinja2
import structlog

from src.db.models.driver import Driver
from src.services.psp_service.base import PspOrderResult

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Windows DLL path helper (mirrors weasyprint_pdf.py in pdf_service)
# ---------------------------------------------------------------------------
_MSYS2_DLL_DIR = r"C:\tools\msys64\mingw64\bin"
if (
    sys.platform == "win32"
    and hasattr(os, "add_dll_directory")
    and os.path.isdir(_MSYS2_DLL_DIR)
):
    os.add_dll_directory(_MSYS2_DLL_DIR)

# ---------------------------------------------------------------------------
# Masking helpers
# ---------------------------------------------------------------------------


def _mask_dob(d: date | None) -> str:
    """Return DOB with month and day replaced by ``**``.

    Example: ``date(1985, 4, 23)`` → ``"**/**/1985"``
    """
    if d is None:
        return "\u2014"
    return f"**/**/{d.year}"


def _mask_dl(dl: str | None) -> str:
    """Return driver license number with all but the last 4 digits masked.

    Example: ``"D123456789"`` → ``"******6789"``
    """
    if not dl:
        return "\u2014"
    visible = dl[-4:]
    masked = "*" * max(0, len(dl) - 4)
    return f"{masked}{visible}"


# ---------------------------------------------------------------------------
# Jinja2 HTML template
# ---------------------------------------------------------------------------

_TEMPLATE_SRC = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PSP Report – {{ driver_name }}</title>
<style>
  /* ---------- base ---------- */
  @page { size: letter; margin: 18mm 18mm 22mm 18mm; }
  body {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 10pt;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
  }
  h1 { font-size: 14pt; margin: 0 0 2px 0; }
  h2 { font-size: 11pt; margin: 14px 0 4px 0; border-bottom: 1px solid #ccc;
       padding-bottom: 3px; }
  /* ---------- header banner ---------- */
  .header-banner {
    background: #1e3a5f;
    color: #ffffff;
    padding: 10px 14px;
    margin-bottom: 14px;
  }
  .header-banner h1 { color: #ffffff; }
  .header-banner .brand { font-size: 8pt; opacity: 0.8; margin-top: 2px; }
  .status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 3px;
    font-size: 9pt;
    font-weight: bold;
    float: right;
    margin-top: 4px;
  }
  .status-clear   { background: #d4edda; color: #155724; }
  .status-review  { background: #fff3cd; color: #856404; }
  .status-other   { background: #e2e3e5; color: #383d41; }
  /* ---------- identity block ---------- */
  .identity-grid {
    display: table;
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 10px;
  }
  .identity-row { display: table-row; }
  .identity-label, .identity-value {
    display: table-cell;
    padding: 3px 8px 3px 0;
    vertical-align: top;
  }
  .identity-label { font-weight: bold; width: 35%; color: #444; }
  /* ---------- summary stats grid ---------- */
  .stats-grid {
    display: table;
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 10px;
  }
  .stats-row { display: table-row; }
  .stat-cell {
    display: table-cell;
    text-align: center;
    border: 1px solid #dee2e6;
    padding: 8px 6px;
    width: 25%;
  }
  .stat-value { font-size: 18pt; font-weight: bold; color: #1e3a5f; }
  .stat-label { font-size: 8pt; color: #555; margin-top: 2px; }
  /* ---------- tables ---------- */
  table.data-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
    font-size: 9pt;
  }
  table.data-table thead tr { background: #1e3a5f; color: #ffffff; }
  table.data-table thead th { padding: 5px 8px; text-align: left; }
  table.data-table tbody tr:nth-child(even) { background: #f8f9fa; }
  table.data-table tbody td { padding: 4px 8px; border-bottom: 1px solid #e9ecef; }
  .empty-note { font-style: italic; color: #777; margin: 6px 0 10px 0; }
  /* ---------- footer ---------- */
  .report-footer {
    margin-top: 20px;
    padding-top: 8px;
    border-top: 1px solid #ccc;
    font-size: 8pt;
    color: #777;
  }
</style>
</head>
<body>

<!-- ======== HEADER ======== -->
<div class="header-banner">
  {% if psp_status == "clear" %}
    <span class="status-badge status-clear">CLEAR</span>
  {% elif psp_status == "review" %}
    <span class="status-badge status-review">REVIEW</span>
  {% else %}
    <span class="status-badge status-other">{{ psp_status | upper }}</span>
  {% endif %}
  <h1>Pre-Employment Screening Program (PSP) Report</h1>
  <div class="brand">Fleetmule &mdash; Powered by FMCSA PSP</div>
</div>

<!-- ======== DRIVER IDENTITY ======== -->
<h2>Driver Identity</h2>
<div class="identity-grid">
  <div class="identity-row">
    <div class="identity-label">Driver Name</div>
    <div class="identity-value">{{ driver_name }}</div>
  </div>
  <div class="identity-row">
    <div class="identity-label">Date of Birth</div>
    <div class="identity-value">{{ masked_dob }}</div>
  </div>
  <div class="identity-row">
    <div class="identity-label">License Number</div>
    <div class="identity-value">{{ masked_dl }}</div>
  </div>
  <div class="identity-row">
    <div class="identity-label">License State</div>
    <div class="identity-value">{{ license_state }}</div>
  </div>
  <div class="identity-row">
    <div class="identity-label">Carrier DOT Number</div>
    <div class="identity-value">{{ carrier_dot }}</div>
  </div>
</div>

<!-- ======== SUMMARY STATS ======== -->
<h2>Summary Statistics</h2>
<div class="stats-grid">
  <div class="stats-row">
    <div class="stat-cell">
      <div class="stat-value">{{ inspections }}</div>
      <div class="stat-label">Inspections (3 yr)</div>
    </div>
    <div class="stat-cell">
      <div class="stat-value">{{ crashes }}</div>
      <div class="stat-label">Crashes (5 yr)</div>
    </div>
    <div class="stat-cell">
      <div class="stat-value">{{ oos_rate }}</div>
      <div class="stat-label">OOS Rate (%)</div>
    </div>
    <div class="stat-cell">
      <div class="stat-value">{{ violations }}</div>
      <div class="stat-label">Total Violations</div>
    </div>
  </div>
</div>

<!-- ======== INSPECTION VIOLATIONS TABLE ======== -->
<h2>Inspection Violations</h2>
{% if violation_rows %}
<table class="data-table">
  <thead>
    <tr>
      <th>Code</th>
      <th>Description</th>
      <th>Count</th>
      <th>Severity</th>
    </tr>
  </thead>
  <tbody>
    {% for row in violation_rows %}
    <tr>
      <td>{{ row.code }}</td>
      <td>{{ row.description }}</td>
      <td>{{ row.count }}</td>
      <td>{{ row.severity }}</td>
    </tr>
    {% endfor %}
  </tbody>
</table>
{% else %}
<p class="empty-note">No inspection violations on record.</p>
{% endif %}

<!-- ======== CRASH HISTORY TABLE ======== -->
<h2>Crash History</h2>
{% if crash_rows %}
<table class="data-table">
  <thead>
    <tr>
      <th>Date</th>
      <th>State</th>
      <th>Fatalities</th>
      <th>Injuries</th>
      <th>Tow Away</th>
      <th>Severity</th>
    </tr>
  </thead>
  <tbody>
    {% for row in crash_rows %}
    <tr>
      <td>{{ row.date }}</td>
      <td>{{ row.state }}</td>
      <td>{{ row.fatalities }}</td>
      <td>{{ row.injuries }}</td>
      <td>{{ row.tow_away }}</td>
      <td>{{ row.severity }}</td>
    </tr>
    {% endfor %}
  </tbody>
</table>
{% else %}
<p class="empty-note">No crashes on record.</p>
{% endif %}

<!-- ======== FOOTER ======== -->
<div class="report-footer">
  <strong>Transaction Key:</strong> {{ trans_key }}&nbsp;&nbsp;|&nbsp;&nbsp;
  <strong>Generated:</strong> {{ generated_at }}&nbsp;&nbsp;|&nbsp;&nbsp;
  Source: FMCSA PSP via Fleetmule
</div>

</body>
</html>
"""

_jinja_env = jinja2.Environment(autoescape=True)
_template = _jinja_env.from_string(_TEMPLATE_SRC)


# ---------------------------------------------------------------------------
# Template context builder
# ---------------------------------------------------------------------------


def _dash(value: object) -> str:
    """Return string representation of *value*, or ``'—'`` when falsy/None."""
    if value is None:
        return "\u2014"
    s = str(value).strip()
    return s if s else "\u2014"


def _build_context(
    driver: Driver,
    raw: dict,
    order: PspOrderResult,
) -> dict:
    """Extract and normalise all template variables from the source objects."""
    driver_info: dict = raw.get("driverInformationResponse") or {}
    summary: dict = raw.get("driverReportSummaryResponse") or {}
    violation_list: list[dict] = raw.get("inspectionViolationSummary") or []
    crash_list: list[dict] = (
        raw.get("crashHistory")
        or raw.get("crashHistoryResponse")
        or raw.get("crashes")
        or []
    )

    # Driver name
    first = _dash(driver.first_name) if driver.first_name else ""
    last = _dash(driver.last_name) if driver.last_name else ""
    driver_name = f"{first} {last}".strip() or "\u2014"

    # PSP status from order
    psp_status = order.status or "unknown"

    # Carrier DOT — stored in raw if provider injected it; fall back to order_id
    carrier_dot = _dash(driver_info.get("dotNumber") or raw.get("_dotNumber"))

    # Trans key
    trans_key = _dash(driver_info.get("transKey") or order.order_id)

    # Summary stats — prefer normalised PspOrderResult fields, fall back to raw
    def _fmt_int(v: int | None, raw_key: str) -> str:
        if v is not None:
            return str(v)
        raw_val = summary.get(raw_key)
        if raw_val is not None:
            try:
                return str(int(raw_val))
            except (TypeError, ValueError):
                pass
        return "\u2014"

    def _fmt_float(v: float | None, raw_key: str) -> str:
        if v is not None:
            return f"{v:.1f}"
        raw_val = summary.get(raw_key)
        if raw_val is not None:
            try:
                return f"{float(raw_val):.1f}"
            except (TypeError, ValueError):
                pass
        return "\u2014"

    inspections = _fmt_int(order.inspection_count, "numInspections")
    crashes = _fmt_int(order.crash_count, "numCrashes")
    oos_rate = _fmt_float(order.oos_rate, "driverOutOfServiceRate")
    violations = _fmt_int(order.violation_count, "totalViolations")

    # Violation rows
    violation_rows = []
    for v in violation_list:
        code = _dash(v.get("violationCode"))
        desc = _dash(v.get("violationDesc") or v.get("description"))
        count = _dash(v.get("violationCount"))
        severity = _dash(v.get("severity"))
        violation_rows.append(
            {"code": code, "description": desc, "count": count, "severity": severity}
        )

    # Crash rows
    crash_rows = []
    for c in crash_list:
        crash_rows.append(
            {
                "date": _dash(
                    c.get("reportDate") or c.get("date") or c.get("crashDate")
                ),
                "state": _dash(c.get("reportState") or c.get("state")),
                "fatalities": _dash(c.get("fatalities") or c.get("fatality")),
                "injuries": _dash(c.get("injuries") or c.get("injury")),
                "tow_away": _dash(c.get("towAway") or c.get("towaway")),
                "severity": _dash(c.get("severity")),
            }
        )

    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    return {
        "driver_name": driver_name,
        "masked_dob": _mask_dob(driver.date_of_birth),
        "masked_dl": _mask_dl(driver.license_number),
        "license_state": _dash(driver.license_state),
        "carrier_dot": carrier_dot,
        "psp_status": psp_status,
        "trans_key": trans_key,
        "inspections": inspections,
        "crashes": crashes,
        "oos_rate": oos_rate,
        "violations": violations,
        "violation_rows": violation_rows,
        "crash_rows": crash_rows,
        "generated_at": generated_at,
    }


# ---------------------------------------------------------------------------
# PDF renderer helpers
# ---------------------------------------------------------------------------


def _render_with_weasyprint(html: str) -> bytes:
    """Render *html* to PDF using WeasyPrint.

    Raises ``RuntimeError`` if native libraries are unavailable.
    """
    try:
        from weasyprint import HTML  # noqa: PLC0415
    except OSError as exc:
        raise RuntimeError(
            "WeasyPrint native GTK3/Pango libraries are missing. "
            "Falling back to xhtml2pdf."
        ) from exc

    pdf_bytes: bytes | None = HTML(string=html).write_pdf()
    if pdf_bytes is None:
        raise RuntimeError("WeasyPrint write_pdf() returned None")
    return pdf_bytes


def _render_with_xhtml2pdf(html: str) -> bytes:
    """Render *html* to PDF using xhtml2pdf (pure-Python fallback)."""
    from xhtml2pdf import pisa  # noqa: PLC0415

    buffer = BytesIO()
    result = pisa.CreatePDF(html, dest=buffer)
    if result.err:
        logger.warning("xhtml2pdf_conversion_warnings", error_count=result.err)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_psp_pdf(driver: Driver, raw: dict, order: PspOrderResult) -> bytes:
    """Build a PSP report PDF and return the raw bytes.

    Args:
        driver: Driver ORM instance (used for name, DOB, DL, state).
        raw:    The FMCSA API response dict (single record — the first element
                of the response array as stored in ``PspOrderResult.raw``).
        order:  Normalised ``PspOrderResult`` from the PSP provider.

    Returns:
        PDF as ``bytes`` starting with ``b"%PDF"``.

    Note:
        This function is synchronous and has **no** DB, S3, or network
        side-effects.  It can be called directly from a background task or
        wrapped in ``asyncio.run_in_executor`` for async contexts.
    """
    context = _build_context(driver, raw, order)
    rendered_html = _template.render(**context)

    # Try WeasyPrint first (high-fidelity output); fall back to xhtml2pdf on
    # environments where native GTK3/Pango libraries are not installed.
    try:
        pdf_bytes = _render_with_weasyprint(rendered_html)
        logger.info("psp_pdf_built_weasyprint", driver_id=driver.id)
    except (RuntimeError, ImportError, OSError):
        logger.warning(
            "psp_pdf_weasyprint_unavailable_using_xhtml2pdf",
            driver_id=driver.id,
        )
        pdf_bytes = _render_with_xhtml2pdf(rendered_html)
        logger.info("psp_pdf_built_xhtml2pdf", driver_id=driver.id)

    return pdf_bytes
