"""
Temporary dev helper — upload a test PNG to S3 and set it as the
clearinghouse_screenshot_s3_key (and/or clearinghouse_limited_screenshot_s3_key)
for a driver, so the screenshot modal can be tested without running Playwright.

Usage:
    cd fleetmule-platform-api
    uv run python scripts/set_test_clearinghouse_screenshot.py --driver-id 130 --type full
    uv run python scripts/set_test_clearinghouse_screenshot.py --driver-id 130 --type limited
    uv run python scripts/set_test_clearinghouse_screenshot.py --driver-id 130 --type both

Options:
    --driver-id   Driver (candidate) ID  [required]
    --type        full | limited | both  [default: full]
    --image       Path to a local PNG to upload (optional — generates a placeholder if omitted)
"""

from __future__ import annotations

import argparse
import asyncio
import struct
import zlib
from pathlib import Path


def _minimal_png(width: int = 800, height: int = 400) -> bytes:
    """Generate a minimal solid-color PNG without any third-party library."""

    def _chunk(name: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + name + data
        return c + struct.pack(">I", zlib.crc32(c[4:]) & 0xFFFFFFFF)

    # IHDR
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = _chunk(b"IHDR", ihdr_data)

    # IDAT — solid #1a3a5c (dark blue) rows
    raw_rows = b""
    for _ in range(height):
        raw_rows += b"\x00" + b"\x1a\x3a\x5c" * width
    compressed = zlib.compress(raw_rows)
    idat = _chunk(b"IDAT", compressed)

    # tEXt watermark
    text = _chunk(b"tEXt", b"Comment\x00Clearinghouse test placeholder")

    iend = _chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + ihdr + idat + text + iend


async def _run(driver_id: int, query_type: str, image_path: str | None) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from fleetmule_core.db.session import AsyncSessionPool
    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.models.driver import Driver

    if image_path:
        png_bytes = Path(image_path).read_bytes()
        print(f"Using image: {image_path} ({len(png_bytes):,} bytes)")
    else:
        png_bytes = _minimal_png()
        print(f"Generated placeholder PNG ({len(png_bytes):,} bytes)")

    s3 = get_s3_service()
    if not s3.is_configured():
        print("ERROR: S3 is not configured — check your .env settings.")
        return

    async with AsyncSessionPool() as db:
        driver = await Driver.find(db, driver_id)
        if not driver:
            print(f"ERROR: Driver {driver_id} not found.")
            return

        print(
            f"Driver: {driver.first_name} {driver.last_name} (client {driver.client_id})"
        )

        base_path = f"clients/{driver.client_id}/drivers/{driver.id}/clearinghouse"

        def _upload(filename: str) -> str:
            key = f"{base_path}/{filename}"
            ok = s3.upload_file(png_bytes, key, "image/png")
            if not ok:
                raise RuntimeError(f"S3 upload failed for {key}")
            print(f"  Uploaded -> {key}")
            return key

        if query_type in ("full", "both"):
            key = _upload("clearinghouse_full_query_test.png")
            driver.clearinghouse_screenshot_s3_key = key

        if query_type in ("limited", "both"):
            key = _upload("clearinghouse_limited_query_test.png")
            driver.clearinghouse_limited_screenshot_s3_key = key

        await driver.save(db)
        print(f"Driver {driver_id} updated successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Set a test Clearinghouse screenshot on a driver."
    )
    parser.add_argument("--driver-id", type=int, required=True, help="Driver ID")
    parser.add_argument("--type", choices=["full", "limited", "both"], default="full")
    parser.add_argument("--image", default=None, help="Path to a local PNG (optional)")
    args = parser.parse_args()

    asyncio.run(_run(args.driver_id, args.type, args.image))


if __name__ == "__main__":
    main()
