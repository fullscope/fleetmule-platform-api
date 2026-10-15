"""Molly Query compiler: guards are checked on the PostgreSQL dialect."""

from __future__ import annotations

import dataclasses

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql, sqlite

from src.services.molly_query.compiler import (
    CatalogConfigError,
    allowed_fields,
    compile_query,
)
from src.services.molly_query.engine import transaction_preamble
from src.services.molly_query.errors import EntityPermissionDenied, QueryError
from src.services.molly_query.schemas import QueryRequest
from src.services.molly_query.types import Relation, TenantScope
from tests.unit.molly_query.support import build_catalog

CLIENT = 4242
VIEWER = {"drivers.read", "documents.read"}
FULL = VIEWER | {"drivers.create"}


def _compile(body: dict, perms=VIEWER, dialect="postgresql", catalog=None):
    return compile_query(
        QueryRequest.model_validate(body),
        catalog=catalog or build_catalog(),
        client_id=CLIENT,
        permissions=perms,
        dialect=dialect,
    )


def _pg(stmt):
    compiled = stmt.compile(dialect=postgresql.dialect())
    return str(compiled), compiled.params


class TestTenantFilter:
    def test_root_table_always_filtered_by_client(self):
        sql, params = _pg(_compile({"entity": "drivers"}).rows)
        assert "client_id" in sql
        assert CLIENT in params.values()

    def test_count_statement_is_filtered_too(self):
        _, params = _pg(_compile({"entity": "drivers"}).count)
        assert CLIENT in params.values()

    def test_any_of_cannot_dissolve_the_tenant_filter(self):
        body = {
            "entity": "drivers",
            "where": [
                {
                    "any_of": [
                        {"field": "status", "op": "eq", "value": "active"},
                        {"field": "first_name", "op": "eq", "value": "Ann"},
                    ]
                }
            ],
        }
        sql, params = _pg(_compile(body).rows)
        assert CLIENT in params.values()
        where = sql.split("WHERE", 1)[1]
        # The tenant predicate is a top-level conjunct, outside the OR group.
        assert where.strip().startswith("drivers_1.client_id")
        assert " OR " in where

    def test_via_scoped_entity_filters_through_its_parent(self):
        sql, params = _pg(_compile({"entity": "document_files"}).rows)
        assert "EXISTS" in sql
        assert "entity_documents" in sql
        assert CLIENT in params.values()

    def test_has_filter_applies_tenant_to_the_related_table(self):
        body = {"entity": "drivers", "where": [{"has": "documents", "where": []}]}
        _, params = _pg(_compile(body).rows)
        assert list(params.values()).count(CLIENT) == 2

    def test_has_through_via_scoped_target_filters_its_parent(self):
        body = {"entity": "documents", "where": [{"has": "files", "where": []}]}
        _, params = _pg(_compile(body).rows)
        # the root, and the files' tenant check through their parent document
        assert list(params.values()).count(CLIENT) == 2

    def test_negated_has_is_not_exists(self):
        body = {
            "entity": "drivers",
            "where": [{"has": "documents", "negate": True}],
        }
        sql, _ = _pg(_compile(body).rows)
        assert "NOT (EXISTS" in sql or "NOT EXISTS" in sql

    def test_unresolvable_via_scope_fails_closed(self):
        catalog = build_catalog()
        files = catalog["document_files"]
        catalog["document_files"] = dataclasses.replace(files, relations={})
        with pytest.raises(CatalogConfigError):
            _compile({"entity": "document_files"}, catalog=catalog)

    def test_via_to_a_many_relation_fails_closed(self):
        catalog = build_catalog()
        files = catalog["document_files"]
        rel = files.relations["document"]
        catalog["document_files"] = dataclasses.replace(
            files,
            relations={"document": Relation(rel.name, rel.target, rel.join, many=True)},
        )
        with pytest.raises(CatalogConfigError):
            _compile({"entity": "document_files"}, catalog=catalog)

    def test_tenant_scope_needs_exactly_one_source(self):
        with pytest.raises(ValueError):
            TenantScope()
        with pytest.raises(ValueError):
            TenantScope(column="client_id", via="x")

    def test_body_cannot_name_a_client(self):
        with pytest.raises(ValidationError):
            QueryRequest.model_validate({"entity": "drivers", "client_id": 1})


class TestBaseFilter:
    def test_base_filter_is_applied(self):
        _, params = _pg(_compile({"entity": "drivers"}).rows)
        assert any(str(v).lower().endswith("archived") for v in params.values())


NEVER_COLUMNS = ["email", "date_of_birth", "notes"]
NEVER_BODIES = [
    lambda c: {"entity": "drivers", "select": [c]},
    lambda c: {"entity": "drivers", "where": [{"field": c, "op": "is_null"}]},
    lambda c: {"entity": "drivers", "group_by": [c]},
    lambda c: {
        "entity": "drivers",
        "select": ["first_name"],
        "order_by": [{"field": c}],
    },
    lambda c: {
        "entity": "drivers",
        "aggregates": [{"fn": "count_distinct", "field": c}],
    },
    lambda c: {
        "entity": "drivers",
        "where": [
            {"has": "documents", "where": []},
            {"any_of": [{"field": c, "op": "not_null"}]},
        ],
    },
]


class TestExposure:
    @pytest.mark.parametrize("column", NEVER_COLUMNS)
    @pytest.mark.parametrize("body", NEVER_BODIES)
    def test_never_and_derived_only_are_refused_everywhere(self, column, body):
        with pytest.raises(QueryError) as err:
            _compile(body(column))
        assert err.value.code == "not_allowed"
        assert column not in err.value.valid

    def test_never_column_inside_has_where_is_refused(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "where": [
                        {
                            "has": "documents",
                            "where": [
                                {
                                    "field": "extracted_data",
                                    "op": "contains",
                                    "value": "x",
                                }
                            ],
                        }
                    ],
                }
            )
        assert err.value.code == "not_allowed"

    def test_never_column_in_via_scoped_entity_is_refused(self):
        with pytest.raises(QueryError) as err:
            _compile({"entity": "document_files", "select": ["s3_key"]})
        assert err.value.code == "not_allowed"

    def test_refusal_does_not_echo_the_filter_value(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "where": [{"field": "email", "op": "eq", "value": "zz-probe-77"}],
                }
            )
        assert "zz-probe-77" not in str(err.value.to_detail())

    def test_derived_field_may_use_a_derived_only_column(self):
        built = _compile({"entity": "drivers", "select": ["first_name", "has_notes"]})
        assert [c.name for c in built.columns] == ["first_name", "has_notes"]

    def test_requires_column_needs_the_extra_permission(self):
        body = {"entity": "drivers", "select": ["license_number"]}
        with pytest.raises(QueryError) as err:
            _compile(body, perms=VIEWER)
        assert err.value.code == "not_allowed"
        assert _compile(body, perms=FULL).columns[0].name == "license_number"

    def test_requires_column_also_gated_in_where(self):
        body = {
            "entity": "drivers",
            "where": [{"field": "license_number", "op": "eq", "value": "X1"}],
        }
        with pytest.raises(QueryError):
            _compile(body, perms=VIEWER)
        assert _compile(body, perms=FULL)

    def test_derived_field_permission(self):
        body = {"entity": "drivers", "select": ["secret_derived"]}
        with pytest.raises(QueryError) as err:
            _compile(body, perms=VIEWER)
        assert err.value.code == "not_allowed"
        assert _compile(body, perms=FULL)

    def test_allowed_fields_hide_unreviewed_and_gated_columns(self):
        spec = build_catalog()["drivers"]
        viewer = set(allowed_fields(spec, VIEWER))
        assert {"first_name", "has_notes", "full_name"} <= viewer
        assert not viewer & {"email", "notes", "license_number", "secret_derived"}
        assert {"license_number", "secret_derived"} <= set(allowed_fields(spec, FULL))

    def test_unknown_field_lists_valid_fields_only(self):
        with pytest.raises(QueryError) as err:
            _compile({"entity": "drivers", "select": ["nope"]})
        assert err.value.code == "unknown_field"
        assert "first_name" in err.value.valid
        assert "email" not in err.value.valid

    def test_unknown_entity_lists_only_permitted_entities(self):
        with pytest.raises(QueryError) as err:
            _compile({"entity": "nope"}, perms={"documents.read"})
        assert err.value.code == "unknown_entity"
        assert "drivers" not in err.value.valid
        assert "documents" in err.value.valid

    def test_entity_permission_is_required(self):
        with pytest.raises(EntityPermissionDenied):
            _compile({"entity": "drivers"}, perms={"documents.read"})

    def test_has_needs_permission_on_the_related_entity(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {"entity": "drivers", "where": [{"has": "documents"}]},
                perms={"drivers.read"},
            )
        assert err.value.code == "not_allowed"


class TestNoRawSql:
    def test_injection_in_field_name_is_an_unknown_field(self):
        with pytest.raises(QueryError) as err:
            _compile({"entity": "drivers", "select": ["first_name; DROP TABLE x"]})
        assert err.value.code == "unknown_field"

    def test_values_are_bound_not_inlined(self):
        payload = "x' OR '1'='1"
        sql, params = _pg(
            _compile(
                {
                    "entity": "drivers",
                    "where": [{"field": "first_name", "op": "eq", "value": payload}],
                }
            ).rows
        )
        assert payload not in sql
        assert payload in params.values()

    def test_like_wildcards_are_escaped(self):
        sql, params = _pg(
            _compile(
                {
                    "entity": "drivers",
                    "where": [
                        {"field": "first_name", "op": "contains", "value": "a%_"}
                    ],
                }
            ).rows
        )
        assert "ESCAPE" in sql
        assert any("a/%/_" in str(v) for v in params.values())

    def test_alias_must_be_a_plain_identifier(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "drivers",
                    "aggregates": [{"fn": "count", "alias": 'x"; DROP'}],
                }
            )


class TestOperatorsAndValues:
    def test_op_must_fit_the_field_type(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "where": [{"field": "first_name", "op": "gt", "value": "a"}],
                }
            )
        assert err.value.code == "bad_op"
        assert "contains" in err.value.valid

    def test_enum_value_is_checked_and_valid_values_listed(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "where": [{"field": "status", "op": "eq", "value": "bogus"}],
                }
            )
        assert err.value.code == "bad_value"
        assert "active" in err.value.valid

    def test_enum_is_case_insensitive(self):
        assert _compile(
            {
                "entity": "drivers",
                "where": [{"field": "status", "op": "in", "value": ["ACTIVE", "Lead"]}],
            }
        )

    def test_null_value_is_directed_to_is_null(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "where": [{"field": "status", "op": "eq", "value": None}],
                }
            )
        assert err.value.code == "bad_value"
        assert "is_null" in err.value.message

    def test_is_null_takes_no_value(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "drivers",
                    "where": [{"field": "status", "op": "is_null", "value": 1}],
                }
            )

    def test_relative_dates_resolve(self):
        _, params = _pg(
            _compile(
                {
                    "entity": "drivers",
                    "where": [
                        {
                            "field": "license_expiry",
                            "op": "between",
                            "value": ["today", "today+30d"],
                        }
                    ],
                }
            ).rows
        )
        assert sum(1 for v in params.values() if hasattr(v, "year")) == 2

    def test_bad_date_is_rejected_without_echo(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "where": [
                        {"field": "license_expiry", "op": "lt", "value": "soon-ish"}
                    ],
                }
            )
        assert err.value.code == "bad_value"
        assert "soon-ish" not in str(err.value.to_detail())

    def test_int_field_rejects_text(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "document_files",
                    "where": [{"field": "size_bytes", "op": "gt", "value": "big"}],
                }
            )

    def test_in_list_is_capped(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "drivers",
                    "where": [
                        {"field": "license_state", "op": "in", "value": ["a"] * 101}
                    ],
                }
            )

    def test_filter_depth_is_capped(self):
        node: dict = {"field": "status", "op": "eq", "value": "active"}
        for _ in range(8):
            node = {"any_of": [node]}
        with pytest.raises(QueryError):
            _compile({"entity": "drivers", "where": [node]})


class TestCaps:
    def test_limit_above_the_inline_maximum_is_rejected(self):
        with pytest.raises(ValidationError):
            QueryRequest.model_validate({"entity": "drivers", "limit": 201})

    def test_a_page_of_200_rows_is_accepted_and_applied(self):
        request = QueryRequest.model_validate({"entity": "drivers", "limit": 200})
        assert request.limit == 200
        _, params = _pg(_compile({"entity": "drivers", "limit": 200}).rows)
        assert 200 in params.values()

    def test_the_default_page_stays_50(self):
        assert QueryRequest.model_validate({"entity": "drivers"}).limit == 50

    def test_limit_and_offset_are_applied(self):
        sql, _ = _pg(_compile({"entity": "drivers", "limit": 10, "offset": 20}).rows)
        assert "LIMIT" in sql and "OFFSET" in sql

    def test_export_ignores_limit_and_offset_and_takes_the_export_cap(self):
        q = _compile({"entity": "drivers", "export": True, "limit": 5, "offset": 20})
        sql, params = _pg(q.rows)
        assert "LIMIT" in sql and 10_000 in params.values()
        assert 20 not in params.values()

    def test_export_row_cap_can_be_lowered_never_raised(self):
        body = QueryRequest.model_validate({"entity": "drivers", "export": True})

        def params_for(cap):
            q = compile_query(
                body,
                catalog=build_catalog(),
                client_id=CLIENT,
                permissions=VIEWER,
                dialect="postgresql",
                row_cap=cap,
            )
            return _pg(q.rows)[1]

        assert 7 in params_for(7).values()
        assert 10_000 in params_for(50_000).values()

    def test_export_keeps_the_guards(self):
        with pytest.raises(EntityPermissionDenied):
            _compile({"entity": "drivers", "export": True}, perms={"documents.read"})
        with pytest.raises(QueryError) as err:
            _compile({"entity": "drivers", "export": True, "select": ["email"]})
        assert err.value.code == "not_allowed"
        sql, _ = _pg(_compile({"entity": "drivers", "export": True}).rows)
        assert "client_id" in sql

    def test_export_preamble_has_the_longer_timeout(self):
        assert "15s" in transaction_preamble("postgresql", export=True)[1]
        assert "3s" in transaction_preamble("postgresql")[1]
        assert transaction_preamble("sqlite", export=True) == []

    def test_rows_are_ordered_stably_for_paging(self):
        sql, _ = _pg(_compile({"entity": "drivers"}).rows)
        assert "ORDER BY drivers_1.id" in sql

    def test_too_many_group_keys(self):
        keys = ["status", "first_name", "last_name", "license_state", "full_name"]
        with pytest.raises(QueryError):
            _compile({"entity": "drivers", "group_by": keys})


class TestGroupingAndAggregates:
    def test_group_by_with_aggregate_and_group_count(self):
        built = _compile(
            {
                "entity": "drivers",
                "group_by": ["status"],
                "aggregates": [{"fn": "count"}],
                "order_by": [{"field": "count", "dir": "desc"}],
            }
        )
        sql, _ = _pg(built.rows)
        assert "GROUP BY" in sql and "count(*) AS count" in sql
        assert built.grouped and built.count is not None
        count_sql, count_params = _pg(built.count)
        assert "GROUP BY" in count_sql and CLIENT in count_params.values()
        assert [c.name for c in built.columns] == ["status", "count"]

    def test_aggregate_only_has_no_count_statement(self):
        built = _compile({"entity": "drivers", "aggregates": [{"fn": "count"}]})
        assert built.count is None

    def test_order_by_when_grouped_must_be_a_group_key_or_alias(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "group_by": ["status"],
                    "aggregates": [{"fn": "count"}],
                    "order_by": [{"field": "first_name"}],
                }
            )
        assert err.value.code == "unknown_field"
        assert err.value.valid == ["count", "status"]

    def test_select_with_aggregates_must_be_group_keys(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "drivers",
                    "select": ["first_name"],
                    "group_by": ["status"],
                    "aggregates": [{"fn": "count"}],
                }
            )

    def test_time_bucket_uses_date_trunc_on_postgres(self):
        built = _compile(
            {
                "entity": "drivers",
                "group_by": [{"field": "date_of_hire", "bucket": "month"}],
                "aggregates": [{"fn": "count"}],
            }
        )
        sql, _ = _pg(built.rows)
        assert "date_trunc('month'" in sql
        assert built.columns[0].name == "date_of_hire_month"

    @pytest.mark.parametrize("bucket", ["day", "week", "month", "quarter", "year"])
    def test_time_bucket_compiles_on_sqlite(self, bucket):
        built = _compile(
            {
                "entity": "drivers",
                "group_by": [{"field": "date_of_hire", "bucket": bucket}],
                "aggregates": [{"fn": "count"}],
            },
            dialect="sqlite",
        )
        assert str(built.rows.compile(dialect=sqlite.dialect()))

    def test_time_bucket_needs_a_date_field(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "drivers",
                    "group_by": [{"field": "first_name", "bucket": "day"}],
                }
            )

    def test_median_is_percentile_cont_on_postgres(self):
        built = _compile(
            {
                "entity": "document_files",
                "aggregates": [{"fn": "median", "field": "size_bytes"}],
            }
        )
        sql, _ = _pg(built.rows)
        assert "percentile_cont(0.5) WITHIN GROUP (ORDER BY" in sql

    def test_percentile_uses_p(self):
        built = _compile(
            {
                "entity": "document_files",
                "aggregates": [{"fn": "percentile", "field": "size_bytes", "p": 0.9}],
            }
        )
        sql, _ = _pg(built.rows)
        assert "percentile_cont(0.9)" in sql

    @pytest.mark.parametrize("fn", ["median", "percentile"])
    def test_percentiles_are_bad_op_on_sqlite(self, fn):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "document_files",
                    "aggregates": [{"fn": fn, "field": "size_bytes", "p": 0.5}],
                },
                dialect="sqlite",
            )
        assert err.value.code == "bad_op"

    def test_sum_needs_a_numeric_field(self):
        with pytest.raises(QueryError) as err:
            _compile(
                {
                    "entity": "drivers",
                    "aggregates": [{"fn": "sum", "field": "first_name"}],
                }
            )
        assert err.value.code == "bad_op"

    def test_percentile_requires_p(self):
        with pytest.raises(QueryError):
            _compile(
                {
                    "entity": "document_files",
                    "aggregates": [{"fn": "percentile", "field": "size_bytes"}],
                }
            )


class TestTransactionGuards:
    def test_postgres_is_read_only_with_a_statement_timeout(self):
        stmts = transaction_preamble("postgresql")
        assert stmts[0] == "SET TRANSACTION READ ONLY"
        assert stmts[1] == "SET LOCAL statement_timeout = '3s'"

    def test_sqlite_skips_both(self):
        assert transaction_preamble("sqlite") == []
