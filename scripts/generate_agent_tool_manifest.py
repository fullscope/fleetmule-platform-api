#!/usr/bin/env python
"""generate_agent_tool_manifest.py — build-time Tier-2 agent tool manifest.

Imports the FastAPI app, calls ``app.openapi()``, and for each operation that
carries at least one ``agent:*`` tag emits a manifest entry:

    {
        "operation_id":          str,          # stable tool name (required)
        "method":                str,          # "GET" | "POST" | …
        "path":                  str,          # "/api/v1/carriers/{client_id}/drivers"
        "summary":               str,          # route summary / description
        "parameters_json_schema": dict,        # merged path+query+body schema
        "agent_domains":         list[str],    # ["hiring", "driver_ops", …]
    }

The output is written to ``artifacts/agent_tool_manifest.json`` as deterministic,
key-sorted JSON.  The top-level object also carries:

    "manifest_version":  int   — bumped on structural format changes
    "generated_from":    str   — hint for consumers about the source
    "entry_count":       int   — number of tool entries in the manifest

Usage::

    # From the fleetmule-api/ root:
    python scripts/generate_agent_tool_manifest.py

    # Generate and also copy to fleetmule-agents (local dev):
    python scripts/generate_agent_tool_manifest.py --sync

    # Or with explicit output path:
    python scripts/generate_agent_tool_manifest.py --output path/to/manifest.json

The script sets minimal env vars required to import the FastAPI app without
connecting to a real database or Redis.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Bootstrap: set env vars required to import src.main without side-effects.
# These must be set BEFORE importing anything from src/.
# ---------------------------------------------------------------------------

os.environ.setdefault("APP_ENV", "dev")
os.environ.setdefault("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("APP_SECRET_KEY", "manifest-gen-dummy-key-32-bytes-min-pad")
os.environ.setdefault(
    "APP_ENCRYPTION_KEY", "VuJ6W_LBvpPNDEKMirRiq2hjvj4bHsYEbToS-wIOOO4="
)

# Ensure the repo root is on sys.path so ``from src.main import app`` works
# when the script is invoked from the repo root.
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_VERSION = 1
ARTIFACTS_DIR = _repo_root / "artifacts"
DEFAULT_OUTPUT = ARTIFACTS_DIR / "agent_tool_manifest.json"
AGENTS_MANIFEST_PATH = (
    _repo_root.parent
    / "fleetmule-agents"
    / "src"
    / "fleetmule_agents"
    / "data"
    / "agent_tool_manifest.json"
)

_AGENT_TAG_PREFIX = "agent:"


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------


def _resolve_ref(ref: str, components: dict[str, Any]) -> dict[str, Any]:
    """Resolve a single JSON ``$ref`` string against the OpenAPI components.

    Only top-level ``#/components/schemas/<name>`` refs are supported.
    Returns an empty dict if the ref cannot be resolved.
    """
    if not ref.startswith("#/components/schemas/"):
        return {}
    schema_name = ref[len("#/components/schemas/") :]
    return components.get("schemas", {}).get(schema_name, {})


def _resolve_schema(
    schema: dict[str, Any],
    components: dict[str, Any],
    seen_refs: set[str] | None = None,
) -> dict[str, Any]:
    """Recursively resolve all ``$ref`` entries in *schema*.

    Makes a deep copy so the original OpenAPI dict is not mutated.
    Handles:
    - Top-level ``{"$ref": "..."}``
    - ``properties`` with ``$ref`` values
    - ``items`` with ``$ref`` values
    - ``allOf`` / ``anyOf`` / ``oneOf`` lists

    ``seen_refs`` tracks ``$ref`` strings already being resolved in the
    current call stack.  When a cycle is detected (a ref that is already
    being expanded appears again) the recursive expansion is skipped and
    an empty dict is returned in its place, preventing infinite recursion.
    """
    if not isinstance(schema, dict):
        return schema

    if seen_refs is None:
        seen_refs = set()

    schema = copy.deepcopy(schema)

    # Direct $ref replacement
    if "$ref" in schema:
        ref = schema["$ref"]
        if ref in seen_refs:
            # Cycle detected — return an empty schema to break the loop.
            return {}
        child_seen = seen_refs | {ref}
        resolved = _resolve_ref(ref, components)
        # Merge any additional keys (e.g. description on the $ref object)
        extra = {k: v for k, v in schema.items() if k != "$ref"}
        merged = _resolve_schema(resolved, components, child_seen)
        merged.update(extra)
        return merged

    # Recurse into common sub-schema locations
    for key in ("properties", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            schema[key] = {
                k: _resolve_schema(v, components, seen_refs)
                for k, v in schema[key].items()
            }

    for key in ("items", "not"):
        if isinstance(schema.get(key), dict):
            schema[key] = _resolve_schema(schema[key], components, seen_refs)

    for key in ("allOf", "anyOf", "oneOf"):
        if isinstance(schema.get(key), list):
            schema[key] = [
                _resolve_schema(s, components, seen_refs) for s in schema[key]
            ]

    return schema


def _build_parameters_schema(
    operation: dict[str, Any],
    components: dict[str, Any],
) -> dict[str, Any]:
    """Build a merged JSON Schema for all inputs to *operation*.

    Merges:
    1. Path + query parameters → individual properties with their schemas.
    2. Request body (``application/json`` media type) → merged into the schema.

    The result is a ``type: object`` schema whose ``properties`` key maps
    parameter/field names to their resolved JSON schemas.  Required parameters
    appear in the top-level ``required`` list.
    """
    properties: dict[str, Any] = {}
    required: list[str] = []

    # --- Path and query parameters ---
    for param in operation.get("parameters", []):
        if not isinstance(param, dict):
            continue
        # Resolve $ref on the parameter object itself
        if "$ref" in param:
            param = _resolve_ref(param["$ref"], components)
        name = param.get("name")
        if not name:
            continue
        param_in = param.get("in", "query")
        # Exclude header parameters — auth/injected headers are never LLM-fillable.
        # The REST client injects them itself.
        if param_in == "header":
            continue
        schema = _resolve_schema(param.get("schema", {}), components)
        # Annotate with the parameter location so downstream consumers can
        # distinguish path templating vs. query string vs. body fields.
        schema["x-param-in"] = param_in
        properties[name] = schema
        if param.get("required"):
            required.append(name)

    # --- Request body ---
    request_body = operation.get("requestBody", {})
    if request_body:
        content = request_body.get("content", {})
        # Prefer application/json; fall back to multipart/form-data
        media_type = content.get("application/json") or content.get(
            "multipart/form-data"
        )
        if media_type:
            body_schema = _resolve_schema(media_type.get("schema", {}), components)
            # If the body is an object with properties, flatten them in
            if body_schema.get("type") == "object" and "properties" in body_schema:
                for field_name, field_schema in body_schema["properties"].items():
                    properties[field_name] = field_schema
                body_required = body_schema.get("required", [])
                for r in body_required:
                    if r not in required:
                        required.append(r)
            else:
                # Non-object body (e.g. a raw string or file upload) — wrap it
                properties["body"] = body_schema
                if request_body.get("required"):
                    required.append("body")

    result: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        result["required"] = sorted(required)
    return result


# ---------------------------------------------------------------------------
# Core manifest builder
# ---------------------------------------------------------------------------


def build_manifest(schema: dict[str, Any]) -> dict[str, Any]:
    """Build the manifest dict from the OpenAPI *schema*.

    Returns the full manifest document (not just the entries list).
    """
    components = schema.get("components", {})
    paths = schema.get("paths", {})

    entries: list[dict[str, Any]] = []

    for path, path_item in sorted(paths.items()):
        for method, operation in sorted(path_item.items()):
            if method not in {
                "get",
                "post",
                "put",
                "patch",
                "delete",
                "head",
                "options",
            }:
                continue
            if not isinstance(operation, dict):
                continue

            tags: list[str] = operation.get("tags", [])
            agent_tags = [t for t in tags if t.startswith(_AGENT_TAG_PREFIX)]
            if not agent_tags:
                continue

            operation_id = operation.get("operationId")
            if not operation_id:
                print(
                    f"  WARNING: {method.upper()} {path} has no operationId — skipping",
                    file=sys.stderr,
                )
                continue

            # Parse domain names from agent:* tags
            agent_domains = sorted(t[len(_AGENT_TAG_PREFIX) :] for t in agent_tags)

            # Build the description the model reads when choosing a tool.
            #
            # Prefer the docstring (OpenAPI ``description``) over ``summary``:
            # FastAPI synthesises ``summary`` from the function name, so it is
            # the operation_id with spaces ("Remove Vehicle From Portal") and
            # says nothing the tool name does not already say. Keyword search
            # over those titles cannot match on intent — a search for "cancel
            # permit" misses the tool that cancels permits — and a model
            # choosing between tools gets no signal about which to pick.
            #
            # The first paragraph carries the intent; later paragraphs are
            # implementation notes for humans reading the API docs, so only
            # the lead is kept and the manifest stays compact. Routes with no
            # docstring still fall back to the synthesised summary.
            description = (operation.get("description") or "").strip()
            lead = description.split("\n\n", 1)[0].strip() if description else ""
            summary = lead or operation.get("summary") or ""
            summary = " ".join(summary.split())
            # Truncate very long descriptions to keep the manifest compact
            if len(summary) > 400:
                summary = summary[:397] + "..."

            # Strip the /api/v1 prefix from paths so the tool caller can use
            # API_BASE_URL + /api/v1 + path as needed, or just strip it here
            # for cleaner tool invocation.
            parameters_schema = _build_parameters_schema(operation, components)

            entry: dict[str, Any] = {
                "agent_domains": agent_domains,
                "method": method.upper(),
                "operation_id": operation_id,
                "parameters_json_schema": parameters_schema,
                "path": path,
                "summary": summary,
            }
            entries.append(entry)

    # Sort entries by operation_id for determinism
    entries.sort(key=lambda e: e["operation_id"])

    return {
        "entry_count": len(entries),
        "generated_from": "fleetmule-api/scripts/generate_agent_tool_manifest.py",
        "manifest_version": MANIFEST_VERSION,
        "tools": entries,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the Tier-2 agent tool manifest from the FastAPI app."
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level (default: 2)",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Also copy the manifest to ../fleetmule-agents/src/fleetmule_agents/data/",
    )
    args = parser.parse_args(argv)

    print("Importing FastAPI app …", flush=True)
    try:
        from src.main import app  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Failed to import app: {exc}", file=sys.stderr)
        return 1

    print("Generating OpenAPI schema …", flush=True)
    schema = app.openapi()

    print("Building manifest …", flush=True)
    manifest = build_manifest(schema)

    # Write output
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=args.indent, sort_keys=True, ensure_ascii=False)
        f.write("\n")

    entry_count = manifest["entry_count"]
    print(
        f"\nManifest written to: {output_path}\n"
        f"  Entries: {entry_count}\n"
        f"  Version: {manifest['manifest_version']}"
    )

    # Sync to fleetmule-agents if requested
    if args.sync:
        import shutil  # noqa: PLC0415

        if AGENTS_MANIFEST_PATH.parent.is_dir():
            shutil.copy2(output_path, AGENTS_MANIFEST_PATH)
            print(f"  Synced to: {AGENTS_MANIFEST_PATH}")
        else:
            print(
                f"  WARNING: --sync skipped — {AGENTS_MANIFEST_PATH.parent} not found",
                file=sys.stderr,
            )

    # Print a short excerpt
    tools = manifest["tools"]
    if tools:
        print("\nFirst entry excerpt:")
        first = tools[0]
        excerpt = {
            "operation_id": first["operation_id"],
            "method": first["method"],
            "path": first["path"],
            "agent_domains": first["agent_domains"],
            "summary": first["summary"][:80] if first["summary"] else "",
        }
        print(json.dumps(excerpt, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
