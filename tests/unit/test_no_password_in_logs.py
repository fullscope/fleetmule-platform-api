"""No log call or print in ``src/`` carries a password (CASA 1.1.2, ENG-1069).

The member invite logged each new user's temporary password, and the bootstrap
printed the initial admin's. Both went to stdout, which reaches CloudWatch;
Logfire's scrubber masked the invite's value, but the stdout line carried it as
written.

A structured logger takes its fields as keyword arguments, so a field named for
a password, or a value read from a name that holds one, is what this refuses.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

# Logger methods, plus the structlog calls that attach a field to every later
# line (``bind``, ``bind_contextvars``).
_LOG_METHODS = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "exception",
        "critical",
        "msg",
        "bind",
        "bind_contextvars",
    }
)

# print() calls allowed to name a password, by (file under src/, function).
_PRINTS_ALLOWED = {
    # The dummy accounts' passwords, printed so a developer can sign in.
    # seed_dev_data refuses to run unless ENV is dev or test.
    ("bootstrap/data_seeder.py", "seed_dev_data"),
}


def _names_a_password(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        name = (
            sub.id
            if isinstance(sub, ast.Name)
            else sub.attr
            if isinstance(sub, ast.Attribute)
            else None
        )
        if name and "password" in name.lower():
            return True
    return False


def _violations(tree: ast.AST, rel: str) -> tuple[list[str], int]:
    """The offending calls in *tree*, and how many log calls were read."""
    found: list[str] = []
    log_calls = 0

    def visit(node: ast.AST, function: str) -> None:
        nonlocal log_calls
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call):
            func = node.func
            # The first positional argument is the event name, a literal.
            fields = list(node.keywords)
            values = node.args[1:]
            if isinstance(func, ast.Attribute) and func.attr in _LOG_METHODS:
                log_calls += 1
                if any(kw.arg and "password" in kw.arg.lower() for kw in fields) or any(
                    _names_a_password(v) for v in values + fields
                ):
                    found.append(f"{rel}:{node.lineno} log.{func.attr}")
            elif (
                isinstance(func, ast.Name)
                and func.id == "print"
                and (rel, function) not in _PRINTS_ALLOWED
                and any(_names_a_password(a) for a in node.args + node.keywords)
            ):
                found.append(f"{rel}:{node.lineno} print")
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "<module>")
    return found, log_calls


def test_no_log_call_or_print_names_a_password():
    found: list[str] = []
    log_calls = 0
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        hits, count = _violations(ast.parse(path.read_text(), str(path)), rel)
        found += hits
        log_calls += count

    # A walk that read nothing would pass on any tree.
    assert log_calls > 1000
    assert found == []


def test_the_check_refuses_what_reached_production():
    invite = """
def invite_member():
    log.info(
        "carrier_invite_user_created",
        email=data.email,
        temporary_password=captured_password,
    )
"""
    bootstrap = """
def ensure_initial_admin():
    print(f"[INITIAL ADMIN] Created super_admin for {email} — password: {raw_password}")
"""
    under_another_name = (
        'def f():\n    logger.warning("x", value=user.hashed_password)\n'
    )

    for source in (invite, bootstrap, under_another_name):
        found, _ = _violations(ast.parse(source), "api/v1/endpoints/carriers.py")
        assert len(found) == 1, source


def test_the_check_leaves_password_free_calls_and_the_dev_seed_alone():
    clean = """
def forgot_password():
    logger.info("password_reset_requested_no_send", email_hash=fingerprint)
"""
    dev_seed = """
def seed_dev_data():
    print(f"[DEV SEED] Created user {user.email} — password: {password}")
"""
    assert _violations(ast.parse(clean), "api/v1/endpoints/auth.py")[0] == []
    assert _violations(ast.parse(dev_seed), "bootstrap/data_seeder.py")[0] == []
    # The same print anywhere else is refused.
    assert _violations(ast.parse(dev_seed), "bootstrap/other.py")[0] != []
