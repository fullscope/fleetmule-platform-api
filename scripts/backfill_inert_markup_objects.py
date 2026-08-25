"""Rewrite S3 objects that are still stored as browser-renderable markup.

Uploads now store markup as an inert type carrying an attachment disposition
(``fleetmule_core.utils.html_documents.storage_headers``), so no URL minted for
one — presigned or otherwise — can render it in a browser.  Objects written
*before* that change kept ``ContentType: text/html`` on the object itself.

Every endpoint that hands out a URL for those keys now forces ``attachment``,
so there is no live hole; this script closes it at rest as well, so the
guarantee no longer depends on every future call site remembering to ask.

The rewrite is a server-side ``copy_object`` onto the same key with
``MetadataDirective=REPLACE``: the bytes never move through this process, only
the response headers S3 will serve them with change.

By default the script runs in **dry-run** mode: it prints what it would rewrite
without making any changes.  Pass ``--execute`` to perform the rewrites.

Note this HEADs every object under the scanned prefixes — a lying header is
exactly what it is looking for, so there is no cheaper way to find candidates.
Use ``--prefix`` to scope a run (repeatable); ``clients/`` covers every
document, attachment, and UnifiedChat key.

Usage (from fleetmule-platform-api/):
    python -m scripts.backfill_inert_markup_objects
    python -m scripts.backfill_inert_markup_objects --prefix clients/ --execute
    python -m scripts.backfill_inert_markup_objects --prefix clients/42/ --execute
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running as a plain script outside a module context.
_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.integrations.s3.s3_service import get_s3_service  # noqa: E402
from fleetmule_core.utils.html_documents import (  # noqa: E402
    NEUTRAL_STORAGE_CONTENT_TYPE,
    is_markup_content_type,
)

# ---------------------------------------------------------------------------
# Core selection logic (factored out for testability)
# ---------------------------------------------------------------------------


@dataclass
class MarkupObject:
    """One stored object that a browser would still render."""

    key: str
    content_type: str
    content_disposition: str | None
    size: int


def needs_rewrite(content_type: str | None, content_disposition: str | None) -> bool:
    """Return True when the stored headers would let a browser render the object.

    An attachment disposition already defeats rendering, so an object that
    carries one is left alone even if its type is markup — rewriting it would
    churn versions for no gain.
    """
    if not is_markup_content_type(content_type):
        return False
    return not (content_disposition or "").strip().lower().startswith("attachment")


def find_markup_objects(
    s3_client,
    bucket: str,
    *,
    prefix: str = "",
    limit: int | None = None,
    on_progress=None,
) -> list[MarkupObject]:
    """Scan *prefix* and return the objects still stored as renderable markup."""
    found: list[MarkupObject] = []
    scanned = 0

    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for entry in page.get("Contents", []):
            key = entry["Key"]
            if key.endswith("/"):
                continue  # directory marker
            scanned += 1
            if on_progress and scanned % 500 == 0:
                on_progress(scanned, len(found))

            try:
                head = s3_client.head_object(Bucket=bucket, Key=key)
            except Exception as exc:  # noqa: BLE001 - one bad key must not stop the sweep
                print(f"  ! head_object failed for {key}: {exc}", file=sys.stderr)
                continue

            content_type = head.get("ContentType")
            disposition = head.get("ContentDisposition")
            if needs_rewrite(content_type, disposition):
                found.append(
                    MarkupObject(
                        key=key,
                        content_type=content_type or "",
                        content_disposition=disposition,
                        size=entry.get("Size", 0),
                    )
                )
                if limit is not None and len(found) >= limit:
                    return found

    if on_progress:
        on_progress(scanned, len(found))
    return found


def rewrite_object(s3_client, bucket: str, key: str) -> None:
    """Replace one object's stored headers with the inert pair.

    ``MetadataDirective=REPLACE`` drops any user metadata the object carried;
    nothing in this codebase writes any, and losing it would be preferable to
    leaving a renderable object in place regardless.
    """
    s3_client.copy_object(
        Bucket=bucket,
        Key=key,
        CopySource={"Bucket": bucket, "Key": key},
        MetadataDirective="REPLACE",
        ContentType=NEUTRAL_STORAGE_CONTENT_TYPE,
        ContentDisposition="attachment",
        ServerSideEncryption="AES256",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find (and optionally rewrite) S3 objects still stored as "
            "browser-renderable markup.  Runs in dry-run mode by default."
        )
    )
    parser.add_argument(
        "--prefix",
        action="append",
        default=None,
        metavar="PREFIX",
        help=(
            "Restrict the scan to a key prefix.  Repeatable.  "
            "Defaults to the whole bucket."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Stop after finding N candidate objects per prefix.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Actually rewrite the objects.  Without this flag, the script is a dry-run.",
    )
    return parser.parse_args()


def main(
    *,
    prefixes: list[str] | None = None,
    limit: int | None = None,
    execute: bool = False,
) -> None:
    s3 = get_s3_service()
    client = s3.s3_client
    bucket = s3.bucket_name

    def _progress(scanned: int, found: int) -> None:
        print(f"  … scanned {scanned} object(s), {found} candidate(s)")

    print(f"Bucket: {bucket}")
    candidates: list[MarkupObject] = []
    for prefix in prefixes or [""]:
        print(f"\nScanning prefix {prefix!r} …")
        candidates.extend(
            find_markup_objects(
                client, bucket, prefix=prefix, limit=limit, on_progress=_progress
            )
        )

    # A key can appear under two overlapping prefixes — rewrite it once.
    unique = {obj.key: obj for obj in candidates}

    print(f"\nObjects still stored as renderable markup: {len(unique)}")
    for obj in unique.values():
        print(
            f"  {obj.key}\n"
            f"    content_type={obj.content_type!r} "
            f"disposition={obj.content_disposition!r} size={obj.size}"
        )

    if not unique:
        print("\nNothing to do.")
        return

    if not execute:
        print("\n[DRY RUN] Pass --execute to rewrite these objects.")
        return

    rewritten = 0
    for key in unique:
        try:
            rewrite_object(client, bucket, key)
        except Exception as exc:  # noqa: BLE001 - report and continue the sweep
            print(f"  ! rewrite failed for {key}: {exc}", file=sys.stderr)
            continue
        rewritten += 1

    print(f"\n[OK] Rewrote {rewritten} of {len(unique)} object(s).")


if __name__ == "__main__":
    args = _parse_args()
    main(prefixes=args.prefix, limit=args.limit, execute=args.execute)
