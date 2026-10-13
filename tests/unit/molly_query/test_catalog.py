"""Molly Query catalog (MQ-01): every entity is tenant-scoped, anything not
reviewed is NEVER, and no table is dropped silently."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

from src.services.molly_query.catalog import CatalogError, _merge_derived, get_catalog
from src.services.molly_query.catalog.builder import (
    _check_definition,
    _check_tenant,
    build_entities,
    load_tables,
    review_columns,
    schema_fields,
)
from src.services.molly_query.catalog.exposure import (
    ENTITY_DEFS,
    EXCLUDED_TABLES,
    never_reason,
)
from src.services.molly_query.types import DerivedField, Exposure, TenantScope

ROOT = Path(__file__).resolve().parents[3]


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_catalog", ROOT / "tools" / "molly_query" / "generate_catalog.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _independent_never(name: str) -> bool:
    """The ticket's list, written separately from the catalog's own patterns."""
    tokens = name.split("_")
    return (
        any(t in {"ssn", "dob", "mfa", "ocr", "password", "totp"} for t in tokens)
        or any(
            s in name
            for s in (
                "birth",
                "secret",
                "token",
                "api_key",
                "s3_key",
                "extracted",
                "password",
                "ip_address",
            )
        )
        or name.endswith(("_url", "_urls"))
        or name == "url"
    )


class TestCatalogShape:
    def test_catalog_builds_with_entities(self):
        catalog = get_catalog()
        assert len(catalog) == len(ENTITY_DEFS) >= 50
        assert {"drivers", "candidates", "vehicles", "documents"} <= set(catalog)

    def test_permissions_exist_in_the_rbac_seed(self):
        from fleetmule_core.rbac.seed import _CARRIER_PERMISSIONS

        keys = {p["key"] for p in _CARRIER_PERMISSIONS}
        for spec in get_catalog().values():
            assert spec.permission in keys, (spec.name, spec.permission)

    def test_labels_and_default_selects_are_allowed_columns(self):
        for spec in get_catalog().values():
            if spec.label_field:
                # The label may be a derived field (full_name) once DERIVED is merged.
                if spec.label_field in spec.derived:
                    assert spec.derived[spec.label_field].requires_permission is None
                else:
                    assert spec.columns[spec.label_field].exposure is Exposure.ALLOWED
            for name in spec.default_select:
                assert spec.columns[name].exposure is Exposure.ALLOWED, spec.name

    def test_relations_point_at_entities_and_compile(self):
        catalog = get_catalog()
        for spec in catalog.values():
            for relation in spec.relations.values():
                target = catalog[relation.target]
                clause = relation.join(spec.table.alias("o"), target.table.alias("i"))
                clause.compile(dialect=postgresql.dialect())

    def test_relations_named_as_molly_says_them(self):
        catalog = get_catalog()
        assert {"documents", "inspections", "assignments"} <= set(
            catalog["drivers"].relations
        )
        assert catalog["violations"].relations["inspection"].many is False
        assert catalog["documents"].relations["driver"].target == "drivers"
        assert catalog["vehicles"].relations["assignments"].many is True

    def test_base_filters_compile_on_both_dialects(self):
        for spec in get_catalog().values():
            if spec.base_filter is None:
                continue
            clause = spec.base_filter(spec.table.alias("t"))
            clause.compile(dialect=postgresql.dialect())
            clause.compile(dialect=sqlite.dialect())
        assert get_catalog()["vehicles"].base_filter is not None
        assert get_catalog()["carriers"].base_filter is not None


class TestTenantScope:
    def test_every_entity_resolves_to_a_client_id_column(self):
        catalog = get_catalog()
        for name, spec in catalog.items():
            current, hops = spec, 0
            while current.tenant.via is not None:
                relation = current.relations[current.tenant.via]
                assert relation.many is False, name
                current = catalog[relation.target]
                hops += 1
                assert hops < 6, f"{name}: scope chain too long"
            column = current.table.c[current.tenant.column]
            assert isinstance(column.type, sa.Integer), name

    def test_via_scope_that_is_not_a_parent_link_raises(self):
        specs = build_entities()
        specs["violations"] = replace(
            specs["violations"], tenant=TenantScope(via="nonsense")
        )
        with pytest.raises(CatalogError):
            _check_tenant(specs)


class TestExposure:
    def test_never_names_are_never_everywhere(self):
        for spec in get_catalog().values():
            for name, column in spec.columns.items():
                if _independent_never(name):
                    assert column.exposure is Exposure.NEVER, (spec.name, name)

    def test_never_names_are_caught_by_the_catalog_rule_on_every_table(self):
        for table in load_tables().values():
            for column in table.columns:
                if _independent_never(column.name):
                    assert never_reason(column.name) is not None, (
                        table.name,
                        column.name,
                    )

    def test_known_sensitive_columns_are_never(self):
        catalog = get_catalog()
        for entity, column in (
            ("drivers", "date_of_birth"),
            ("drivers", "hashed_password"),
            ("drivers", "application_token"),
            ("drivers", "psp_report_url"),
            ("drivers", "clearinghouse_screenshot_s3_key"),
            ("drivers", "psp_raw_response"),
            ("driver_applications", "ssn"),
            ("driver_applications", "submission_ip"),
            ("documents", "extracted_data"),
        ):
            assert catalog[entity].columns[column].exposure is Exposure.NEVER

    def test_every_allowed_column_is_in_a_read_schema_of_its_entity(self):
        for defn in ENTITY_DEFS:
            spec = get_catalog()[defn.name]
            fields = set().union(*(schema_fields(s) for s in defn.schemas))
            for name, column in spec.columns.items():
                if column.exposure is Exposure.ALLOWED:
                    assert name in fields, (defn.name, name)

    def test_columns_no_read_schema_returns_are_never(self):
        for defn in ENTITY_DEFS:
            spec = get_catalog()[defn.name]
            fields = set().union(*(schema_fields(s) for s in defn.schemas))
            gated = set().union(*(schema_fields(s) for s, _ in defn.requires_from))
            for name, column in spec.columns.items():
                if name not in fields and name not in gated:
                    assert column.exposure is Exposure.NEVER, (defn.name, name)

    def test_requires_columns_carry_the_permission_the_app_checks(self):
        from fleetmule_core.rbac.seed import _CARRIER_PERMISSIONS

        keys = {p["key"] for p in _CARRIER_PERMISSIONS}
        for spec in get_catalog().values():
            for column in spec.columns.values():
                if column.exposure is Exposure.REQUIRES:
                    assert column.requires_permission in keys

    def test_requires_comes_from_a_gated_schema(self):
        defn = replace(
            next(d for d in ENTITY_DEFS if d.name == "documents"),
            schemas=(),
            requires_from=(
                ("fleetmule_core.schemas.document:EntityDocumentRead", "hiring.view"),
            ),
        )
        rows = review_columns(defn, load_tables()[defn.table])
        gated = [r for r in rows if r.exposure is Exposure.REQUIRES]
        assert gated
        assert {r.requires_permission for r in gated} == {"hiring.view"}

    def test_credential_secret_columns_are_never(self):
        from fleetmule_core.constants.credential_secrets import ALL_LOGIN_SECRET_FIELDS

        for spec in get_catalog().values():
            for name in ALL_LOGIN_SECRET_FIELDS:
                if name in spec.columns:
                    assert spec.columns[name].exposure is Exposure.NEVER

    def test_ssn_and_dob_are_not_bulk_selectable(self):
        for spec in get_catalog().values():
            for name, column in spec.columns.items():
                tokens = name.split("_")
                if "ssn" in tokens or "birth" in name or "dob" in tokens:
                    assert column.exposure is Exposure.NEVER, (spec.name, name)

    def test_json_and_storage_columns_are_never(self):
        for spec in get_catalog().values():
            for name, column in spec.columns.items():
                if isinstance(spec.table.c[name].type, sa.JSON):
                    assert column.exposure is Exposure.NEVER, (spec.name, name)

    def test_app_visible_contact_and_licence_columns_follow_the_read_schemas(self):
        catalog = get_catalog()
        for entity in ("drivers", "candidates"):
            for column in (
                "license_number",
                "license_state",
                "license_class",
                "phone",
                "email",
            ):
                assert catalog[entity].columns[column].exposure is Exposure.ALLOWED

    def test_allowing_a_never_name_fails_the_build(self):
        tables = load_tables()
        defn = next(d for d in ENTITY_DEFS if d.name == "driver_applications")
        columns = build_entities()[defn.name].columns
        columns["ssn"] = replace(columns["ssn"], exposure=Exposure.ALLOWED)
        with pytest.raises(CatalogError, match="NEVER"):
            _check_definition(defn, tables[defn.table], columns)

    def test_an_unreadable_label_fails_the_build(self):
        tables = load_tables()
        defn = next(d for d in ENTITY_DEFS if d.name == "vehicles")
        columns = build_entities()[defn.name].columns
        never_column = next(
            n for n, c in columns.items() if c.exposure is Exposure.NEVER
        )
        with pytest.raises(CatalogError, match="not an allowed"):
            _check_definition(
                replace(defn, label=never_column), tables[defn.table], columns
            )


ROW_LEVEL_TABLES = ("tasks", "subtasks", "task_attachments")


class TestRowLevelVisibility:
    def test_entities_the_app_hides_per_user_are_excluded(self):
        catalog = get_catalog()
        entity_tables = {spec.table.name for spec in catalog.values()}
        for table in ROW_LEVEL_TABLES:
            assert EXCLUDED_TABLES[table] == "row-level visibility not modelled"
            assert table not in entity_tables
        assert not {"tasks", "subtasks", "task_attachments"} & set(catalog)


class TestCoverage:
    def test_excluded_tables_are_absent_from_the_catalog(self):
        entity_tables = {spec.table.name for spec in get_catalog().values()}
        assert not entity_tables & set(EXCLUDED_TABLES)
        for table in (
            "users",
            "audit_logs",
            "client_credentials",
            "user_payment_cards",
        ):
            assert table in EXCLUDED_TABLES
            assert table not in entity_tables

    def test_generator_table_list_is_catalog_plus_excluded(self):
        listed = set(_generator().list_tables())
        entity_tables = {spec.table.name for spec in get_catalog().values()}
        assert listed == entity_tables | set(EXCLUDED_TABLES)

    def test_review_document_is_current(self):
        doc = ROOT / "docs" / "molly-query" / "COLUMN-REVIEW.md"
        assert doc.read_text(encoding="utf-8") == _generator().render()


class TestDerivedMerge:
    def _field(self, name):
        return DerivedField(name=name, type="string", expression=lambda t: t.c.id)

    def test_derived_fields_attach_by_entity_name(self, monkeypatch):
        from src.services.molly_query import derived

        monkeypatch.setattr(
            derived, "DERIVED", {"drivers": [self._field("full_name")], "nope": []}
        )
        merged = _merge_derived(build_entities())
        assert "full_name" in merged["drivers"].derived
        assert merged["drivers"].label_field == "full_name"
        assert merged["vehicles"].derived == {}

    def test_derived_name_clash_with_a_column_raises(self, monkeypatch):
        from src.services.molly_query import derived

        monkeypatch.setattr(derived, "DERIVED", {"drivers": [self._field("status")]})
        with pytest.raises(CatalogError, match="collides"):
            _merge_derived(build_entities())
