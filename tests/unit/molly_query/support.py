"""A small Molly Query catalog built from real models, for engine tests.

drivers (column-scoped) with documents (column-scoped) and document_files
(scoped only through its document), covering every exposure class.
"""

from __future__ import annotations

import sqlalchemy as sa
from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
from fleetmule_core.models.driver import Driver, DriverStatus

from src.services.molly_query.types import (
    ColumnSpec,
    DerivedField,
    EntitySpec,
    Exposure,
    Relation,
    TenantScope,
)

A = Exposure.ALLOWED


def build_catalog() -> dict[str, EntitySpec]:
    drivers = EntitySpec(
        name="drivers",
        table=Driver.__table__,
        permission="drivers.read",
        tenant=TenantScope(column="client_id"),
        description="Employed drivers and hiring candidates.",
        columns={
            "first_name": ColumnSpec("first_name", "string", A),
            "last_name": ColumnSpec("last_name", "string", A),
            "status": ColumnSpec("status", "enum", A),
            "date_of_hire": ColumnSpec("date_of_hire", "datetime", A),
            "license_expiry": ColumnSpec("license_expiry", "datetime", A),
            "license_state": ColumnSpec("license_state", "string", A),
            "license_number": ColumnSpec(
                "license_number",
                "string",
                Exposure.REQUIRES,
                requires_permission="drivers.create",
            ),
            "notes": ColumnSpec("notes", "text", Exposure.DERIVED_ONLY),
            "date_of_birth": ColumnSpec("date_of_birth", "date", Exposure.NEVER),
            "email": ColumnSpec("email", "string", Exposure.NEVER),
        },
        derived={
            "has_notes": DerivedField(
                "has_notes", "bool", lambda t: t.c.notes.is_not(None), "Has notes."
            ),
            "full_name": DerivedField(
                "full_name",
                "string",
                lambda t: t.c.first_name + " " + t.c.last_name,
                "First and last name.",
            ),
            "secret_derived": DerivedField(
                "secret_derived",
                "int",
                lambda t: t.c.id,
                requires_permission="drivers.create",
            ),
        },
        relations={
            "documents": Relation(
                "documents",
                "documents",
                lambda outer, inner: sa.and_(
                    inner.c.entity_id == outer.c.id,
                    inner.c.entity_type == "driver",
                ),
            )
        },
        default_select=("first_name", "last_name", "status"),
        base_filter=lambda t: t.c.status != DriverStatus.archived,
        label_field="full_name",
    )
    documents = EntitySpec(
        name="documents",
        table=EntityDocument.__table__,
        permission="documents.read",
        tenant=TenantScope(column="client_id"),
        description="Filed documents.",
        columns={
            "document_type": ColumnSpec("document_type", "string", A),
            "status": ColumnSpec("status", "enum", A),
            "expiry_date": ColumnSpec("expiry_date", "datetime", A),
            "extracted_data": ColumnSpec("extracted_data", "text", Exposure.NEVER),
        },
        relations={
            "files": Relation(
                "files",
                "document_files",
                lambda outer, inner: inner.c.document_id == outer.c.id,
            )
        },
        default_select=("document_type", "status", "expiry_date"),
    )
    files = EntitySpec(
        name="document_files",
        table=EntityDocumentFile.__table__,
        permission="documents.read",
        tenant=TenantScope(via="document"),
        description="Files of a document.",
        columns={
            "filename": ColumnSpec("filename", "string", A),
            "size_bytes": ColumnSpec("size_bytes", "int", A),
            "s3_key": ColumnSpec("s3_key", "string", Exposure.NEVER),
        },
        relations={
            "document": Relation(
                "document",
                "documents",
                lambda outer, inner: outer.c.document_id == inner.c.id,
                many=False,
            )
        },
        default_select=("filename", "size_bytes"),
    )
    return {e.name: e for e in (drivers, documents, files)}
