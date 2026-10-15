"""No catch-all handler puts the caught exception's text in a response (ENG-993).

``except Exception as exc: raise HTTPException(500, detail=f"...: {exc}")``
and ``return {"error": str(exc)}`` sent SQL, bound parameters and provider
URLs — from the FMCSA sync, the API key — to the caller and, on agent-tagged
routes, to Molly. The cause belongs in the log; the response gets a fixed
message.
"""

import ast
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
ROUTE_DIRS = (_REPO / "src/api/v1/endpoints", _REPO / "src/routes")

#: Deliberate exceptions, each with why the text may go back.
ALLOWED = {
    # The text is the caller's own MCP server's answer, truncated, and it is
    # what they need to fix their own connector.
    ("mcp_connectors.py", "test_my_mcp_connector"),
    # Already passed through _validation_error_text, which keeps only the
    # vendor's own, credential-free message.
    ("screening_integrations.py", "validate_screening_integration"),
    # Only a ValueError's text goes back, and core's order_psp raises those
    # with messages written for the user (missing fields, FMCSA statusDetail
    # mapped to a fix); the handler is broad only to give the claim back.
    ("candidates.py", "run_psp"),
}

_BROAD = {"Exception", "BaseException"}


def _is_broad(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(getattr(t, "id", getattr(t, "attr", None)) in _BROAD for t in types)


def _mentions(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))


def leaks(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` of each catch-all handler returning its exception."""
    found = []
    tree = ast.parse(source)
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for handler in ast.walk(func):
            if not (
                isinstance(handler, ast.ExceptHandler)
                and handler.name
                and _is_broad(handler)
            ):
                continue
            for node in ast.walk(handler):
                callee = getattr(node, "func", None)
                if (
                    (
                        isinstance(node, ast.Call)
                        and getattr(callee, "id", getattr(callee, "attr", None))
                        == "HTTPException"
                        and any(
                            kw.arg == "detail" and _mentions(kw.value, handler.name)
                            for kw in node.keywords
                        )
                    )
                    or (
                        isinstance(node, ast.Return)
                        and node.value is not None
                        and _mentions(node.value, handler.name)
                    )
                    or (
                        # A payload built in the handler and returned later — the
                        # FMCSA sync's ``{"status": "failed", "error": str(e)}``.
                        isinstance(node, ast.Dict)
                        and any(
                            v is not None and _mentions(v, handler.name)
                            for v in node.values
                        )
                    )
                ):
                    found.append((func.name, node.lineno))
    return found


def _route_files() -> list[Path]:
    return sorted(p for d in ROUTE_DIRS for p in d.glob("*.py"))


def test_no_route_returns_a_caught_exceptions_text():
    files = _route_files()
    assert len(files) > 50, "route modules not found"
    offenders = [
        f"{path}:{line} ({func})"
        for path in files
        for func, line in leaks(path.read_text())
        if (path.name, func) not in ALLOWED
    ]
    assert offenders == []


def test_every_allowed_exception_still_exists():
    """An allowlist entry for code that no longer leaks is a stale exemption."""
    present = {
        (path.name, func)
        for path in _route_files()
        for func, _ in leaks(path.read_text())
    }
    assert ALLOWED <= present


@pytest.mark.parametrize(
    ("body", "caught"),
    [
        ('raise HTTPException(status_code=500, detail=f"Failed: {exc}")', True),
        ("return {'error': str(exc)}", True),
        ("result = {'status': 'failed', 'error': str(exc)}", True),
        ('raise HTTPException(status_code=500, detail="Failed")', False),
        ('logger.error("x", error=str(exc))\n        return None', False),
    ],
)
def test_the_scan_bites(body: str, caught: bool):
    source = f"""
async def handler():
    try:
        pass
    except Exception as exc:
        {body}
"""
    assert bool(leaks(source)) is caught
