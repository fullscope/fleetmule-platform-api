"""Template service: upload, convert, compile, and generate PDFs from document templates."""

import asyncio
import re
from datetime import UTC, date, datetime
from io import BytesIO

import mammoth
import structlog
from fleetmule_core.models.client import Client
from fleetmule_core.models.document import (
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.document_template import (
    DocumentTemplate,
    DocumentTemplateCategory,
)
from fleetmule_core.models.driver import Driver, Vehicle

logger = structlog.get_logger()

# Regex that matches {{category.field}} placeholder tokens
_PLACEHOLDER_RE = re.compile(
    r"\{\{([a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*)\}\}"
)


class TemplateService:
    """Service for document template upload, conversion, compilation, and PDF generation."""

    # ------------------------------------------------------------------
    # Public synchronous / utility helpers
    # ------------------------------------------------------------------

    def detect_placeholders(self, html_content: str) -> list[str]:
        """Return unique placeholder keys found in *html_content*.

        Scans for ``{{category.field}}`` patterns and returns the inner keys
        (e.g. ``["company.name", "driver.fullName"]``).  Order is preserved;
        duplicates are removed.
        """
        seen: set[str] = set()
        result: list[str] = []
        for match in _PLACEHOLDER_RE.finditer(html_content):
            key = match.group(1)
            if key not in seen:
                seen.add(key)
                result.append(key)
        return result

    def build_context(
        self,
        client: Client,
        driver: Driver | None = None,
        vehicle: Vehicle | None = None,
        financial_fields: dict | None = None,
        custom_fields: dict | None = None,
    ) -> dict:
        """Map DB model instances to a flat template context dictionary.

        The returned dict is structured as ``{"category": {"field": "value"}}``
        so that a lookup for placeholder ``company.name`` resolves to
        ``context["company"]["name"]``.
        """
        now = datetime.now(UTC)

        # ---- company ----
        company: dict = {
            "name": client.name or "",
            "usdot": client.usdot_number or "",
            "usdot_number": client.usdot_number or "",
            "mc_number": client.mc_number or "",
            "address": client.address or "",
            "city": client.city or "",
            "state": client.state or "",
            "zip": client.zip_code or "",
            "zip_code": client.zip_code or "",
        }

        # ---- driver ----
        driver_ctx: dict = {}
        if driver is not None:
            first = driver.first_name or ""
            last = driver.last_name or ""
            driver_ctx = {
                "fullName": f"{first} {last}".strip(),
                "firstName": first,
                "lastName": last,
                "licenseNumber": driver.license_number or "",
                "licenseState": driver.license_state or "",
                "licenseClass": driver.license_class or "",
                "licenseExpiry": (
                    _format_date(driver.license_expiry) if driver.license_expiry else ""
                ),
                "dateOfBirth": (
                    _format_date(driver.date_of_birth) if driver.date_of_birth else ""
                ),
                "email": driver.email or "",
                "phone": driver.phone or "",
            }

        # ---- vehicle ----
        vehicle_ctx: dict = {}
        if vehicle is not None:
            vehicle_ctx = {
                "vin": vehicle.vin or "",
                "unitNumber": vehicle.unit_number or "",
                "make": vehicle.make or "",
                "model": vehicle.model or "",
                "year": str(vehicle.year) if vehicle.year is not None else "",
                "licensePlate": vehicle.license_plate or "",
                "type": vehicle.type.value if vehicle.type else "",
            }

        # ---- date ----
        date_ctx: dict = {
            "today": now.strftime("%m/%d/%Y"),
            "year": str(now.year),
            "month": str(now.month).zfill(2),
            "day": str(now.day).zfill(2),
            "iso": now.strftime("%Y-%m-%d"),
        }

        # ---- agreement ----
        agreement_ctx: dict = {
            "effectiveDate": now.strftime("%m/%d/%Y"),
            "signatureDate": now.strftime("%m/%d/%Y"),
            "title": "",  # overridden by generate_document when template name is available
        }

        # ---- financial (pass-through) ----
        financial_ctx: dict = financial_fields or {}

        # ---- custom (pass-through) ----
        custom_ctx: dict = custom_fields or {}

        return {
            "company": company,
            "driver": driver_ctx,
            "vehicle": vehicle_ctx,
            "date": date_ctx,
            "agreement": agreement_ctx,
            "financial": financial_ctx,
            "custom": custom_ctx,
        }

    def compile_template(
        self, html_content: str, context: dict
    ) -> tuple[str, list[str]]:
        """Replace ``{{category.field}}`` tokens with resolved values.

        Returns ``(compiled_html, unresolved_placeholder_keys)``.  Tokens that
        cannot be resolved are left as-is and their keys are returned in the
        second element of the tuple.  This method never raises on missing data.
        """
        unresolved: list[str] = []

        def replacer(match: re.Match) -> str:
            key = match.group(1)
            category, _, field = key.partition(".")
            category_ctx = context.get(category)
            if not isinstance(category_ctx, dict):
                unresolved.append(key)
                return match.group(0)
            value = category_ctx.get(field)
            if value is None:
                unresolved.append(key)
                return match.group(0)
            return str(value)

        compiled = _PLACEHOLDER_RE.sub(replacer, html_content)
        return compiled, unresolved

    # ------------------------------------------------------------------
    # Async conversion helpers
    # ------------------------------------------------------------------

    async def convert_docx_to_html(self, file_bytes: bytes) -> str:
        """Convert a .docx file (as raw bytes) to HTML using mammoth.

        Runs the blocking mammoth call in an executor to avoid blocking the
        event loop.
        """

        def _convert() -> str:
            buf = BytesIO(file_bytes)
            result = mammoth.convert_to_html(buf)
            if result.messages:
                for msg in result.messages:
                    logger.debug(
                        "mammoth_conversion_message",
                        message=str(msg),
                    )
            return result.value

        html = await asyncio.get_event_loop().run_in_executor(None, _convert)
        logger.info("template_docx_converted_to_html", html_length=len(html))
        return html

    async def generate_pdf(self, compiled_html: str) -> bytes:
        """Convert compiled HTML to PDF bytes using WeasyPrint.

        WeasyPrint is imported lazily inside this method so that the module can
        be loaded in environments where the required native GTK/Pango/GObject
        system libraries are absent (e.g. during unit tests).

        Runs the blocking WeasyPrint call in an executor to avoid blocking the
        event loop.
        """
        from weasyprint import HTML  # lazy import — requires native GTK libraries

        def _render() -> bytes:
            return HTML(string=compiled_html).write_pdf()

        pdf_bytes = await asyncio.get_event_loop().run_in_executor(None, _render)
        logger.info("template_pdf_generated", size_bytes=len(pdf_bytes))
        return pdf_bytes

    # ------------------------------------------------------------------
    # High-level pipeline methods
    # ------------------------------------------------------------------

    async def upload_template(
        self,
        db,
        file_bytes: bytes,
        filename: str,
        name: str,
        category: DocumentTemplateCategory,
        description: str | None,
        created_by: int | None,
        client_id: int | None,
        s3_service,
    ) -> DocumentTemplate:
        """Full upload pipeline for a document template.

        1. Upload the original .docx file to S3.
        2. Convert it to HTML via mammoth.
        3. Detect ``{{placeholder}}`` keys in the resulting HTML.
        4. Persist and return a :class:`DocumentTemplate` record.
        """
        # 1. Upload raw .docx to S3
        timestamp = int(datetime.now(UTC).timestamp())
        s3_key = f"templates/{timestamp}_{filename}"
        s3_service.upload_file(
            file_content=file_bytes,
            object_name=s3_key,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        logger.info("template_docx_uploaded", s3_key=s3_key)

        # 2. Convert to HTML
        html_content = await self.convert_docx_to_html(file_bytes)

        # 3. Detect placeholders
        placeholders = self.detect_placeholders(html_content)
        logger.info(
            "template_placeholders_detected",
            count=len(placeholders),
            placeholders=placeholders,
        )

        # 4. Persist
        template = DocumentTemplate(
            name=name,
            category=category,
            description=description,
            s3_key=s3_key,
            content_html=html_content,
            placeholders=placeholders,
            is_global=client_id is None,
            client_id=client_id,
            created_by=created_by,
        )
        await template.save(db)
        logger.info("template_saved", template_id=template.id, name=name)
        return template

    async def generate_document(
        self,
        db,
        template_id: int,
        client_id: int,
        driver_id: int | None,
        vehicle_id: int | None,
        financial_fields: dict | None,
        custom_fields: dict | None,
        s3_service,
        user_id: int | None = None,
    ) -> EntityDocument:
        """Full document generation pipeline.

        1. Load the :class:`DocumentTemplate`.
        2. Load :class:`Client`, optional :class:`Driver` and :class:`Vehicle`.
        3. Build template context.
        4. Compile the template (replace placeholders).
        5. Generate a PDF.
        6. Upload the PDF to S3.
        7. Create and persist :class:`EntityDocument` + :class:`EntityDocumentFile`.
        8. Return the :class:`EntityDocument`.
        """
        from sqlmodel import select

        # 1. Load template
        template = await DocumentTemplate.find(db, template_id)
        if template is None:
            raise ValueError(f"DocumentTemplate {template_id} not found")
        if not template.content_html:
            raise ValueError(
                f"DocumentTemplate {template_id} has no HTML content — "
                "was it uploaded correctly?"
            )

        # 2. Load related entities
        client = await Client.find(db, client_id)
        if client is None:
            raise ValueError(f"Client {client_id} not found")

        driver: Driver | None = None
        if driver_id is not None:
            result = await db.execute(
                select(Driver).where(
                    Driver.id == driver_id, Driver.client_id == client_id
                )
            )
            driver = result.scalars().first()
            if driver is None:
                raise ValueError(f"Driver {driver_id} not found for client {client_id}")

        vehicle: Vehicle | None = None
        if vehicle_id is not None:
            result = await db.execute(
                select(Vehicle).where(
                    Vehicle.id == vehicle_id, Vehicle.client_id == client_id
                )
            )
            vehicle = result.scalars().first()
            if vehicle is None:
                raise ValueError(
                    f"Vehicle {vehicle_id} not found for client {client_id}"
                )

        # 3. Build context
        context = self.build_context(
            client=client,
            driver=driver,
            vehicle=vehicle,
            financial_fields=financial_fields,
            custom_fields=custom_fields,
        )
        # Inject template name as agreement title
        context["agreement"]["title"] = template.name

        # 4. Compile template
        compiled_html, unresolved = self.compile_template(
            template.content_html, context
        )
        if unresolved:
            logger.warning(
                "template_compile_unresolved_placeholders",
                template_id=template_id,
                unresolved=unresolved,
            )

        # 5. Generate PDF
        pdf_bytes = await self.generate_pdf(compiled_html)

        # 6. Upload PDF to S3
        now = datetime.now(UTC)
        timestamp = int(now.timestamp())
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", template.name)
        pdf_filename = f"{safe_name}_{timestamp}.pdf"
        pdf_s3_key = f"documents/generated/{client_id}/{pdf_filename}"
        s3_service.upload_file(
            file_content=pdf_bytes,
            object_name=pdf_s3_key,
            content_type="application/pdf",
        )
        logger.info(
            "template_generated_pdf_uploaded",
            s3_key=pdf_s3_key,
            size_bytes=len(pdf_bytes),
        )

        # 7. Determine entity linkage
        entity_type = EntityType.carrier
        entity_id: int | None = None
        if driver is not None:
            entity_type = EntityType.driver
            entity_id = driver.id
        elif vehicle is not None:
            entity_type = EntityType.vehicle
            entity_id = vehicle.id

        # 8. Persist EntityDocument
        document = EntityDocument(
            client_id=client_id,
            entity_type=entity_type,
            entity_id=entity_id,
            document_type=template.category.value,
            notes=f"Generated from template: {template.name}",
        )
        await document.save(db)

        # 9. Persist EntityDocumentFile
        doc_file = EntityDocumentFile(
            document_id=document.id,
            s3_key=pdf_s3_key,
            filename=pdf_filename,
            mime_type="application/pdf",
            size_bytes=len(pdf_bytes),
            is_primary=True,
            uploaded_at=now,
            uploaded_by_id=str(user_id) if user_id is not None else None,
        )
        await doc_file.save(db)

        logger.info(
            "template_document_created",
            document_id=document.id,
            template_id=template_id,
            client_id=client_id,
        )
        return document


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _format_date(dt: date | datetime) -> str:
    """Format a date-like value as MM/DD/YYYY."""
    try:
        return dt.strftime("%m/%d/%Y")
    except Exception:
        return str(dt)


# Singleton instance
template_service = TemplateService()

__all__ = ["TemplateService", "template_service"]
