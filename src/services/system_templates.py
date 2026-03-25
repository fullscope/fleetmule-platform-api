"""Sync file-based system templates into the database."""

import json
from pathlib import Path

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.esign import (
    EsignCategory,
    EsignStatus,
    EsignTemplate,
    RendererType,
)

logger = structlog.get_logger(__name__)

TEMPLATES_DIR = Path(__file__).parent.parent / "templates" / "system"


async def sync_system_templates(db: AsyncSession) -> None:
    """Read system template folders and upsert into esign_templates.

    Each subdirectory of src/templates/system/ should contain:
      - meta.json: name, description, renderer_type, category, signer_roles
      - fields.json: fields definition (sections array)
      - template.html: HTML content with {{placeholders}}
    """
    if not TEMPLATES_DIR.exists():
        logger.info("system_templates_dir_missing", path=str(TEMPLATES_DIR))
        return

    for template_dir in sorted(TEMPLATES_DIR.iterdir()):
        if not template_dir.is_dir():
            continue

        meta_path = template_dir / "meta.json"
        fields_path = template_dir / "fields.json"
        html_path = template_dir / "template.html"

        if not meta_path.exists():
            logger.warning("system_template_missing_meta", dir=template_dir.name)
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        template_name = meta["name"]

        # Load optional files
        fields_def = None
        if fields_path.exists():
            fields_def = json.loads(fields_path.read_text(encoding="utf-8"))
            # Merge signer_roles from meta into fields definition
            if "signer_roles" in meta:
                fields_def["signer_roles"] = meta["signer_roles"]

        content_html = None
        if html_path.exists():
            content_html = html_path.read_text(encoding="utf-8")

        # Find existing global template by name
        result = await db.execute(
            select(EsignTemplate).where(
                EsignTemplate.name == template_name,
                EsignTemplate.is_global == True,  # noqa: E712
            )
        )
        existing = result.scalars().first()

        try:
            if existing:
                changed = False
                if content_html is not None and existing.content_html != content_html:
                    existing.content_html = content_html
                    changed = True
                if fields_def is not None and existing.fields_definition != fields_def:
                    existing.fields_definition = fields_def
                    changed = True
                if meta.get("renderer_type"):
                    renderer = RendererType(meta["renderer_type"])
                    if existing.renderer_type != renderer:
                        existing.renderer_type = renderer
                        changed = True
                # System templates must always be active
                if existing.status != EsignStatus.active:
                    existing.status = EsignStatus.active
                    changed = True
                if changed:
                    await existing.save(db)
                    logger.info("system_template_updated", name=template_name)
                else:
                    logger.debug("system_template_unchanged", name=template_name)
            else:
                new_template = EsignTemplate(
                    name=template_name,
                    description=meta.get("description"),
                    renderer_type=RendererType(meta.get("renderer_type", "html")),
                    category=EsignCategory(meta.get("category", "onboarding")),
                    is_global=True,
                    is_importable=True,
                    content_html=content_html,
                    fields_definition=fields_def,
                )
                await new_template.save(db)
                logger.info(
                    "system_template_created",
                    name=template_name,
                    id=new_template.id,
                )
        except Exception:
            logger.exception(
                "system_template_sync_failed",
                name=template_name,
                dir=template_dir.name,
            )
