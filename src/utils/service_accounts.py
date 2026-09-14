"""Keeping service accounts out of queries about people.

Here rather than beside the route dependencies in ``src.deps.rbac``, so the
workers can use it too: ``src.deps.rbac`` imports ``src.api.deps``, and a Celery
task filtering a query has no reason to load the request layer. The routes keep
importing it from ``src.deps.rbac``, which re-exports it.
"""

from fleetmule_core.models.user import User
from sqlalchemy import true


def not_service_account():
    """SQL clause that keeps service accounts out of lists and counts of people.

    A service account — today only Molly — holds a real carrier role, so every
    query over ``user_carrier_roles`` counts it unless told not to: a member
    list, an assignee picker, a team-members seat count, "the first member" a
    job attributes its work to, the check that a supplied user id is a member.
    Join ``users`` and add this to the ``where``.

    The column is looked up rather than referenced because ``users.is_service``
    arrives with a ``fleetmule-core`` release this repo does not pin yet. Until
    the pin moves it is absent, ``true()`` leaves every query unchanged, and no
    service account can exist to be counted.
    """
    column = getattr(User, "is_service", None)
    return true() if column is None else column.is_(False)
