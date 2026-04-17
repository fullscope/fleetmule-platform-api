from datetime import datetime
from typing import Optional
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlmodel import Column, Field, Relationship, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class EsignCategory(CIEnum):
    onboarding = "onboarding"
    safety = "safety"
    contract = "contract"
    pev = "pev"


class EsignStatus(CIEnum):
    active = "active"
    archived = "archived"


class EsignAgreementEntityType(CIEnum):
    driver = "driver"
    employer = "employer"


class EsignAgreementStatus(CIEnum):
    pending = "pending"
    partially_signed = "partially_signed"
    completed = "completed"
    voided = "voided"


class EsignPackageStatus(CIEnum):
    pending = "pending"
    in_progress = "in_progress"
    completed = "completed"
    voided = "voided"


class EsignSignerRole(CIEnum):
    signer = "signer"
    viewer = "viewer"


class EsignSignerStatus(CIEnum):
    pending = "pending"
    sent = "sent"
    viewed = "viewed"
    signed = "signed"
    declined = "declined"


class EsignEventType(CIEnum):
    viewed = "viewed"
    signed = "signed"
    email_sent = "email_sent"


class EsignArtifactType(CIEnum):
    final_pdf = "final_pdf"
    audit_log = "audit_log"


class RendererType(CIEnum):
    html = "html"
    pdf_overlay = "pdf_overlay"
    weasyprint = "weasyprint"


class EsignPackageBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    entity_type: EsignAgreementEntityType = Field(nullable=False)
    entity_id: int = Field(nullable=False, index=True)
    signer_name: str = Field(nullable=False, max_length=100)
    signer_email: str = Field(nullable=False, max_length=255)
    status: EsignPackageStatus = Field(default=EsignPackageStatus.pending)
    completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    archived_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )


class EsignPackage(EsignPackageBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_packages"

    id: int | None = Field(default=None, primary_key=True)
    uuid: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )
    signer_token: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )

    agreements: list["EsignAgreement"] = Relationship(
        back_populates="package",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "lazy": "selectin"},
    )


class EsignTemplateBase(SQLModel):
    is_global: bool = Field(default=False)
    is_importable: bool = Field(default=True)
    client_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    description: str | None = Field(default=None)
    category: EsignCategory = Field(default=EsignCategory.onboarding)
    s3_key: str | None = Field(default=None, max_length=1024)
    status: EsignStatus = Field(default=EsignStatus.active)

    # HTML document template with {{field_id}} placeholders (form-based flow)
    content_html: str | None = Field(
        default=None,
        sa_column=Column("content_html", sa.Text, nullable=True),
    )

    # JSON definition of placeholders: { id, type, x, y, page, required }
    fields_definition: dict | None = Field(
        default={},
        sa_column=Column("fields", sa.JSON, nullable=True),
    )

    # Rendering path selector
    renderer_type: RendererType = Field(default=RendererType.html)

    # Field coordinate mappings for pdf_overlay renderer
    overlay_config: dict | None = Field(
        default=None,
        sa_column=Column("overlay_config", sa.JSON, nullable=True),
    )


class EsignTemplate(EsignTemplateBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_templates"

    id: int | None = Field(default=None, primary_key=True)

    # Template locking — prevents edits/deletions once published
    locked_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    locked_by_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )


class EsignTemplatePackageBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    description: str | None = Field(
        default=None,
        sa_column=Column("description", sa.Text, nullable=True),
    )
    status: EsignStatus = Field(default=EsignStatus.active)


class EsignTemplatePackage(
    EsignTemplatePackageBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "esign_template_packages"

    id: int | None = Field(default=None, primary_key=True)

    items: list["EsignTemplatePackageItem"] = Relationship(
        back_populates="package",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "lazy": "selectin"},
    )


class EsignTemplatePackageItemBase(SQLModel):
    package_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_template_packages.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    template_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_templates.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    order: int = Field(default=1)


class EsignTemplatePackageItem(
    EsignTemplatePackageItemBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "esign_template_package_items"
    __table_args__ = (
        sa.UniqueConstraint(
            "package_id", "template_id", name="uq_template_package_item"
        ),
    )

    id: int | None = Field(default=None, primary_key=True)

    package: Optional["EsignTemplatePackage"] = Relationship(back_populates="items")
    template: Optional["EsignTemplate"] = Relationship(
        sa_relationship_kwargs={"lazy": "selectin"},
    )


class EsignAgreementBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    template_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_templates.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        ),
    )
    name: str | None = Field(default=None, max_length=255)
    entity_type: EsignAgreementEntityType = Field(nullable=False)
    entity_id: int = Field(nullable=False, index=True)
    status: EsignAgreementStatus = Field(default=EsignAgreementStatus.pending)

    completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    archived_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    # Package reference (nullable — individual agreements have no package)
    package_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_packages.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    package_order: int | None = Field(default=None)

    # Merged field values from all signers (form-based flow)
    field_values: dict | None = Field(
        default={},
        sa_column=Column("field_values", sa.JSON, nullable=True),
    )


class EsignAgreement(
    EsignAgreementBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "esign_agreements"

    id: int | None = Field(default=None, primary_key=True)
    uuid: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )

    signers: list["EsignSigner"] = Relationship(
        back_populates="agreement",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "lazy": "selectin"},
    )
    template: Optional["EsignTemplate"] = Relationship(
        sa_relationship_kwargs={"lazy": "selectin"},
    )
    package: Optional["EsignPackage"] = Relationship(back_populates="agreements")


class EsignSignerBase(SQLModel):
    agreement_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=100)
    email: str = Field(nullable=False, max_length=255)
    role: EsignSignerRole = Field(default=EsignSignerRole.signer)
    order: int = Field(default=1)  # signing order
    status: EsignSignerStatus = Field(default=EsignSignerStatus.pending)

    signed_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    ip_address: str | None = Field(default=None, max_length=50)
    signature_data: str | None = Field(default=None, max_length=500000)

    # Fields filled by this signer (audit trail per signer, form-based flow)
    filled_fields: dict | None = Field(
        default={},
        sa_column=Column("filled_fields", sa.JSON, nullable=True),
    )

    # Email address to send a signed document copy to (None = no copy requested)
    send_copy_email: str | None = Field(default=None, max_length=255)


class EsignSigner(EsignSignerBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_signers"

    id: int | None = Field(default=None, primary_key=True)
    token: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )

    agreement: Optional["EsignAgreement"] = Relationship(back_populates="signers")


class EsignEventBase(SQLModel):
    agreement_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    type: EsignEventType = Field(nullable=False)
    description: str = Field(nullable=False)
    ip_address: str | None = Field(default=None, max_length=50)
    user_agent: str | None = Field(default=None, max_length=500)


class EsignEvent(EsignEventBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_events"

    id: int | None = Field(default=None, primary_key=True)


class EsignArtifactBase(SQLModel):
    agreement_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    type: EsignArtifactType = Field(nullable=False)
    s3_key: str = Field(nullable=False, max_length=1024)
    filename: str = Field(nullable=False, max_length=255)
    size_bytes: int = Field(default=0)


class EsignArtifact(EsignArtifactBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_artifacts"

    id: int | None = Field(default=None, primary_key=True)
