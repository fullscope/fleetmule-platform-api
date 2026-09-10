"""Every module under ``src/`` imports against the pinned ``fleetmule-core``.

This repo lands changes *before* the sibling release they need — that is the
protocol, not an accident — so for a window `main` runs against a
`fleetmule-core` that does not yet carry the symbols the new code uses. The
repo's answer is a deliberate ``ModuleNotFoundError`` guard at each site that
reaches for one, and the guard only works if the module holding it can itself
be imported.

The failure this catches is the one a guard cannot: a **module-level**
``from fleetmule_core... import NAME`` on the router chain. FastAPI imports
``src.main`` → ``api.py`` → every endpoint module at start-up, so one missing
name there is not a skipped feature, it is a process that will not boot — and
it takes the guards down with it, since they live in modules that can no longer
be imported.

Nothing else asks the question reliably. A developer with an editable checkout
of the sibling repo has every symbol installed, so their suite is green on the
one machine where the question matters — which is why the check to run before
pushing is this file *at the declared pin*, not the suite under an editable
install.

Be clear about what this adds over the suite simply failing. A module on the
conftest import path (``src.main`` and everything ``api.py`` reaches) already
takes the whole run down as a collection error, and this test never gets to
run — it names the cause instead of leaving an opaque abort. Its own coverage
is the other ~400 modules, which nothing imports until something needs them: a
worker task, a service reached only from Celery, an endpoint behind a flag.

The rule, which is the repo's own and needs no list to maintain:

* ``ModuleNotFoundError`` for a ``fleetmule_core`` module is **allowed** — that
  is the pin window, and a guard is expected to be handling it.
* Any ``ImportError`` is **not**. A module that exists and does not carry the
  name is a broken release, or a name this repo reached for too early — and no
  ``ModuleNotFoundError`` guard catches it.
* Anything else failing to import is a plain bug.

So this needs no allowlist and no maintenance: when the pin moves, the allowed
failures simply stop happening.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest


def _all_src_modules() -> list[str]:
    import src

    return sorted(
        module.name for module in pkgutil.walk_packages(src.__path__, prefix="src.")
    )


def test_every_module_imports_or_fails_only_on_the_pin_window():
    modules = _all_src_modules()
    # A sweep that enumerated nothing would pass silently — the failure mode
    # this whole file exists to close, one level up.
    assert len(modules) > 100, f"only found {len(modules)} modules under src/"

    offenders: list[str] = []
    allowed: list[str] = []

    for name in modules:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing.startswith("fleetmule_core"):
                allowed.append(f"{name}: {missing}")
            else:
                offenders.append(f"{name}: ModuleNotFoundError({missing})")
        except ImportError as exc:
            # Reached when the module is present and the *name* is not — which
            # is what a premature `from fleetmule_core... import X` looks like,
            # and what no ModuleNotFoundError guard will catch.
            offenders.append(f"{name}: ImportError({exc})")
        except Exception as exc:  # noqa: BLE001 — reported, not swallowed
            offenders.append(f"{name}: {type(exc).__name__}({exc})")

    assert not offenders, (
        "modules that do not import against the pinned fleetmule-core:\n  "
        + "\n  ".join(offenders)
        + "\n\nA ModuleNotFoundError for a fleetmule_core *module* is the pin "
        "window and is allowed. An ImportError for a *name* is not: the module "
        "is there and the release does not carry the symbol, so every guard "
        "written for this window sits in a module that can no longer import. "
        "Read the default locally (getattr with the same fallback core uses) "
        "until the pin moves.\n"
        f"\nAllowed pin-window skips this run: {allowed or 'none'}"
    )
