"""Unit tests for src/api/v1/pagination.py — apply_sorting() coverage."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.api.v1.pagination import SortParams, apply_sorting


class TestApplySorting:
    def test_sort_by_valid_column_asc(self):
        """sort_by in allowed_columns with order=asc calls column.asc()."""
        stmt = MagicMock()
        col = MagicMock()
        asc_expr = MagicMock()
        col.asc.return_value = asc_expr

        params = SortParams(sort_by="name", sort_order="asc")
        result = apply_sorting(stmt, params, {"name": col})

        col.asc.assert_called_once()
        stmt.order_by.assert_called_once_with(asc_expr)
        assert result == stmt.order_by.return_value

    def test_sort_by_valid_column_desc(self):
        """sort_by in allowed_columns with order=desc calls column.desc()."""
        stmt = MagicMock()
        col = MagicMock()
        desc_expr = MagicMock()
        col.desc.return_value = desc_expr

        params = SortParams(sort_by="created_at", sort_order="desc")
        result = apply_sorting(stmt, params, {"created_at": col})

        col.desc.assert_called_once()
        stmt.order_by.assert_called_once_with(desc_expr)
        assert result == stmt.order_by.return_value

    def test_sort_by_unknown_falls_back_to_default(self):
        """sort_by not in allowed_columns uses default_column."""
        stmt = MagicMock()
        default_col = MagicMock()
        desc_expr = MagicMock()
        default_col.desc.return_value = desc_expr

        params = SortParams(sort_by="unknown", sort_order="desc")
        result = apply_sorting(
            stmt, params, {"name": MagicMock()}, default_column=default_col
        )

        default_col.desc.assert_called_once()
        stmt.order_by.assert_called_once_with(desc_expr)
        assert result == stmt.order_by.return_value

    def test_sort_by_none_falls_back_to_default(self):
        """sort_by=None with default_column provided uses default_column."""
        stmt = MagicMock()
        default_col = MagicMock()
        asc_expr = MagicMock()
        default_col.asc.return_value = asc_expr

        params = SortParams(sort_by=None, sort_order="asc")
        result = apply_sorting(
            stmt, params, {"name": MagicMock()}, default_column=default_col
        )

        default_col.asc.assert_called_once()
        stmt.order_by.assert_called_once_with(asc_expr)
        assert result == stmt.order_by.return_value

    def test_sort_by_none_no_default_returns_unchanged(self):
        """sort_by=None with no default returns the statement unchanged."""
        stmt = MagicMock()

        params = SortParams(sort_by=None, sort_order="desc")
        result = apply_sorting(stmt, params, {"name": MagicMock()})

        stmt.order_by.assert_not_called()
        assert result is stmt

    def test_sort_by_unknown_no_default_returns_unchanged(self):
        """sort_by not in allowed_columns with no default returns the statement unchanged."""
        stmt = MagicMock()

        params = SortParams(sort_by="nonexistent", sort_order="asc")
        result = apply_sorting(stmt, params, {"name": MagicMock()})

        stmt.order_by.assert_not_called()
        assert result is stmt

    def test_nulls_last_applies_only_to_the_named_columns(self):
        """A listed column gets NULLS LAST in both directions; others do not."""
        for order in ("asc", "desc"):
            stmt = MagicMock()
            col = MagicMock()
            ordered = getattr(col, order).return_value

            apply_sorting(
                stmt,
                SortParams(sort_by="expiry", sort_order=order),
                {"expiry": col},
                nulls_last=frozenset({"expiry"}),
            )

            stmt.order_by.assert_called_once_with(ordered.nulls_last.return_value)

    def test_the_default_column_is_not_given_nulls_last(self):
        stmt = MagicMock()
        default = MagicMock()

        apply_sorting(
            stmt,
            SortParams(sort_by=None, sort_order="desc"),
            {"expiry": MagicMock()},
            default_column=default,
            nulls_last=frozenset({"expiry"}),
        )

        stmt.order_by.assert_called_once_with(default.desc.return_value)
