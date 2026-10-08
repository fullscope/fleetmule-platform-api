"""Tolerant free-text search: split a query into terms and match them all."""

import re
from collections.abc import Sequence
from typing import Any

from fleetmule_core.db.utils import escape_ilike
from sqlalchemy import and_, or_
from sqlalchemy.sql.elements import ColumnElement

# A term starts and ends with a word character and may carry the punctuation
# real names and emails use inside it ("hamza.driver@x.com", "W-9", "O'Brien",
# "AT&T"). Anything else — a stray "[" or a trailing comma — separates terms
# instead of becoming part of one, so "test[" searches for "test".
_TERM_RE = re.compile(r"\w(?:[\w.@+'&-]*\w)?")

# Each term adds one ILIKE per searched column; cap them so a long query
# cannot fan out into hundreds of clauses.
MAX_SEARCH_TERMS = 8


def search_terms(search: str | None) -> list[str]:
    """Return the distinct terms in *search*, in order, case-insensitively."""
    terms: list[str] = []
    seen: set[str] = set()
    for term in _TERM_RE.findall(search or ""):
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    return terms[:MAX_SEARCH_TERMS]


def match_all_terms(
    search: str | None,
    columns: Sequence[Any],
) -> ColumnElement[bool] | None:
    """Clause requiring every term in *search* to appear in at least one column.

    Returns ``None`` when *search* holds no terms (blank, or punctuation only),
    so callers skip filtering exactly as they do for an empty search.
    """
    terms = search_terms(search)
    if not terms:
        return None
    return and_(
        *(
            or_(*(column.ilike(f"%{escape_ilike(term)}%") for column in columns))
            for term in terms
        )
    )
