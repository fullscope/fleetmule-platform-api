"""New York OSCAR "Request Vehicle List (HUT)" support.

OSCAR returns a carrier's HUT/AFC vehicle inventory asynchronously: the
"Request Vehicle List" form emails a ``HUTVehicleList.CSV`` to the address
entered rather than rendering it inline. To route each emailed CSV back to the
carrier that requested it — across many carriers requesting at once — every
request uses a per-**carrier** tagged reply address:

    molly+hut-<carrierId>-<sig>@fleetmule.com

where ``sig`` is a short HMAC of the carrier id keyed with ``SECRET_KEY``. The
inventory fetch is per-carrier (a single fetch record per carrier + portal), so
the carrier id is the stable routing key — no per-run token is needed. When the
CSV lands in the shared inbox, the inbound webhook verifies the signature and
dispatches ingestion for that carrier's fetch (a forged/mismatched tag is
rejected). This mirrors the UnifiedChat forwarding-address scheme in
``unifiedchat_service.inbox_channels`` (``generate_carrier_uid`` /
``build_forwarding_address``).

This module is provider-neutral and is imported by both the worker (to build
the reply address) and the inbound-email task (to detect + route the CSV), so
neither sibling depends on the other.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io

import structlog

from src.settings.settings import get_settings
from src.utils.secret_compare import secrets_equal

logger = structlog.get_logger(__name__)

# Plus-tag prefix that marks an OSCAR HUT vehicle-list reply address.
_HUT_TAG_PREFIX = "hut-"
# HMAC namespace so a carrier-id signature can't be reused in another context.
_HUT_SIG_NAMESPACE = "permit-hut"
# Signature length (hex chars) embedded in the plus-tag — 8 hex ≈ 32 bits,
# ample to reject spoofed tags while keeping the local-part short.
_HUT_SIG_LEN = 8


def _split_email(addr: str) -> tuple[str, str]:
    """Split ``local@domain`` into its parts (``("", "")`` when malformed)."""
    if not addr or "@" not in addr:
        return "", ""
    local, _, domain = addr.partition("@")
    return local, domain


def _hut_signature(carrier_id: int) -> str:
    """Deterministic short HMAC of a carrier id, keyed with ``SECRET_KEY``."""
    secret = get_settings().SECRET_KEY.get_secret_value().encode("utf-8")
    msg = f"{_HUT_SIG_NAMESPACE}:{int(carrier_id)}".encode()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()[:_HUT_SIG_LEN]


def hut_reply_address(carrier_id: int) -> str:
    """Build the per-carrier tagged reply address OSCAR emails the CSV to.

    ``molly@fleetmule.com`` → ``molly+hut-<carrierId>-<sig>@fleetmule.com``. The
    base comes from ``APP_PERMITS__HUT_REPLY_BASE``.
    """
    base = (get_settings().permits.hut_reply_base or "").strip()
    local, domain = _split_email(base)
    if not local or not domain:
        raise ValueError(
            "APP_PERMITS__HUT_REPLY_BASE must be a full email address "
            f"(local@domain); got {base!r}"
        )
    sig = _hut_signature(carrier_id)
    return f"{local}+{_HUT_TAG_PREFIX}{int(carrier_id)}-{sig}@{domain}"


def parse_hut_carrier_id(to_address: str) -> int | None:
    """Extract + verify a carrier id from a HUT reply address.

    Returns the carrier id only when the address carries a ``+hut-<id>-<sig>``
    plus-tag whose signature matches (rejecting forged or corrupted tags);
    otherwise ``None``.
    """
    local, _ = _split_email(to_address or "")
    if not local or "+" not in local:
        return None
    # OSCAR (and some mail relays) echo the reply address back upper-cased, so
    # match the plus-tag case-insensitively — the tag we generate is all
    # lower-case (``hut-`` prefix + lower-case hex signature), so folding the
    # received tag to lower-case normalizes both the prefix check and the
    # signature comparison below.
    tag = local.split("+", 1)[1].lower()
    if not tag.startswith(_HUT_TAG_PREFIX):
        return None
    rest = tag[len(_HUT_TAG_PREFIX) :]  # "<id>-<sig>"
    parts = rest.split("-")
    if len(parts) != 2:
        return None
    id_str, sig = parts
    # ``isdigit()`` is not the same predicate as "``int()`` will take this":
    # superscripts and other numeric characters pass it and raise. ``int()``
    # also refuses a digit string past CPython's conversion cap, and nothing
    # upstream bounds the local-part length — both would raise ``ValueError``
    # out of the worker, which is the failure this parser exists to avoid.
    if not id_str.isdecimal() or not sig:
        return None
    try:
        carrier_id = int(id_str)
    except ValueError:
        return None
    if not secrets_equal(sig, _hut_signature(carrier_id)):
        logger.warning("permit_hut_bad_signature", to_address=to_address)
        return None
    return carrier_id


# Column header (OSCAR CSV) → the normalized key that
# ``permit_sync._normalize_portal_vehicle`` already understands.
_HUT_CSV_FIELD_MAP = {
    "VIN": "VIN",
    "Vehicle Make": "Make",
    "Vehicle Year": "ModelYear",
    "License Plate Number": "PlateNumber",
    "License Plate Jur": "RegisteredState",
    "Owner Equip Number": "UnitNumber",
}


def parse_hut_vehicle_list_csv(raw: bytes | str) -> list[dict]:
    """Parse a ``HUTVehicleList.CSV`` into raw portal-vehicle dicts.

    Each row is mapped to the PascalCase keys the snapshot normalizer reads
    (``VIN``/``Make``/``ModelYear``/``PlateNumber``/``RegisteredState``/
    ``UnitNumber``) while every original column (``Series``, ``Permit Number``,
    ``Unloaded Weight``, ``Gross Weight``, ``Permit Issue Date`` …) is retained
    on the same dict so it is preserved verbatim in ``PermitPortalVehicle.
    portal_data``.
    """
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict] = []
    for row in reader:
        # Normalize header whitespace (and drop the stray None key csv adds for
        # ragged rows) before mapping.
        clean = {
            (k.strip() if k else k): (v.strip() if isinstance(v, str) else v)
            for k, v in row.items()
            if k is not None
        }
        if not any(clean.values()):
            continue  # skip blank trailing lines
        raw_vehicle = dict(clean)
        for csv_col, norm_key in _HUT_CSV_FIELD_MAP.items():
            if csv_col in clean and clean[csv_col]:
                raw_vehicle[norm_key] = clean[csv_col]
        rows.append(raw_vehicle)
    return rows


def _is_hut_csv_attachment(att: dict) -> bool:
    """True when an attachment looks like OSCAR's HUT vehicle-list CSV."""
    filename = str(att.get("filename") or "").lower()
    ctype = str(att.get("content_type") or "").lower()
    if "hutvehiclelist" in filename.replace(" ", ""):
        return True
    return filename.endswith(".csv") or "csv" in ctype


def maybe_route_hut_email(payload: dict) -> bool:
    """Detect an OSCAR HUT vehicle-list email and dispatch its ingestion.

    Returns ``True`` when the email is a HUT vehicle-list reply (a recognized
    ``+hut-`` recipient) so the caller stops before UnifiedChat handling — these
    are OSCAR system emails, not carrier conversations. Currently resolves the
    CSV bytes through Resend's Receiving API (the shared inbox is Resend
    inbound); other providers are consumed but logged as unsupported.
    """
    recipients = list(payload.get("to_addresses") or []) + list(
        payload.get("cc_addresses") or []
    )
    carrier_id = next(
        (cid for addr in recipients if (cid := parse_hut_carrier_id(addr)) is not None),
        None,
    )
    if carrier_id is None:
        return False

    attachments = payload.get("attachments") or []
    csv_att = next((a for a in attachments if _is_hut_csv_attachment(a)), None)
    resend_email_id = payload.get("resend_email_id") or ""

    if not csv_att or not resend_email_id:
        # It IS a HUT reply (valid signed tag) — consume it so it doesn't leak
        # into UnifiedChat — but we can't fetch the CSV. The stale-fetch sweeper
        # will fail the carrier's fetch if no usable CSV ever arrives.
        logger.warning(
            "permit_hut_email_unresolved_attachment",
            carrier_id=carrier_id,
            has_attachment=bool(csv_att),
            has_resend_id=bool(resend_email_id),
            provider=payload.get("provider"),
        )
        return True

    from src.workers.celery_app import app as celery_app

    celery_app.send_task(
        "src.workers.tasks.permit_sync.ingest_hut_vehicle_list",
        args=[carrier_id, resend_email_id, csv_att.get("attachment_id") or ""],
        queue="permits",
    )
    logger.info(
        "permit_hut_email_routed",
        carrier_id=carrier_id,
        filename=csv_att.get("filename"),
    )
    return True
