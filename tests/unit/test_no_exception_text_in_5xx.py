"""No 5xx response detail carries the text of a caught exception (ENG-1045).

A driver's, HTTP client's or provider SDK's message embeds the statement and
its parameters, a URL with its query string, or the provider's own response —
none of it is the caller's to read. The handler logs the exception instead and
answers with fixed wording.

Walks every module under ``src/`` for ``HTTPException(status_code=<5xx>,
detail=...)`` raised inside an ``except ... as <name>`` block and refuses a
``detail`` built from ``<name>``: an f-string interpolating it, ``str(<name>)``
or ``repr(<name>)``, or the bare name.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"


def _status(call: ast.Call) -> int | None:
    node = next((k.value for k in call.keywords if k.arg == "status_code"), None)
    if node is None and call.args:
        node = call.args[0]
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Attribute) and node.attr.startswith("HTTP_"):
        return int(node.attr.split("_")[1])
    return None


def _uses(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(node))


def _leaks(detail: ast.AST, names: set[str]) -> bool:
    if isinstance(detail, ast.Name):
        return detail.id in names
    if isinstance(detail, ast.JoinedStr):
        return any(
            isinstance(v, ast.FormattedValue) and _uses(v.value, names)
            for v in detail.values
        )
    if isinstance(detail, ast.Call) and isinstance(detail.func, ast.Name):
        return detail.func.id in {"str", "repr"} and _uses(detail, names)
    return False


class _Finder(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.bound: list[str] = []
        self.found: list[str] = []
        self.checked = 0

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.bound.append(node.name)
        self.generic_visit(node)
        if node.name:
            self.bound.pop()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        status = _status(node) if name == "HTTPException" else None
        if status is not None and status >= 500 and self.bound:
            self.checked += 1
            detail = next((k.value for k in node.keywords if k.arg == "detail"), None)
            if detail is not None and _leaks(detail, set(self.bound)):
                rel = self.path.relative_to(SRC.parent)
                self.found.append(f"{rel}:{node.lineno}")
        self.generic_visit(node)


def _scan(source: str, path: Path = SRC / "x.py") -> _Finder:
    finder = _Finder(path)
    finder.visit(ast.parse(source))
    return finder


def test_no_5xx_detail_carries_exception_text():
    found: list[str] = []
    checked = 0
    for path in sorted(SRC.rglob("*.py")):
        finder = _scan(path.read_text(), path)
        found += finder.found
        checked += finder.checked
    # Hundreds of 5xx raises sit inside handlers; a scan that saw none is
    # looking in the wrong place.
    assert checked > 100
    assert found == []


def test_scan_flags_each_spelling():
    for detail in ('f"Failed: {exc}"', "str(exc)", "repr(exc)", "exc", 'f"{exc!s}"'):
        source = (
            "try:\n    pass\nexcept Exception as exc:\n"
            f"    raise HTTPException(status_code=502, detail={detail})\n"
        )
        assert len(_scan(source).found) == 1, detail


def test_scan_leaves_fixed_wording_and_4xx_alone():
    source = (
        "try:\n    pass\nexcept Exception as exc:\n"
        '    raise HTTPException(status_code=500, detail="Failed to sync")\n'
        "try:\n    pass\nexcept ValueError as exc:\n"
        "    raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc))\n"
    )
    finder = _scan(source)
    assert finder.found == []
    assert finder.checked == 1
