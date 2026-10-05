"""Fields of a driver row that only the platform's integrations write."""

from typing import Any

from fastapi import HTTPException, status

#: The drug-test integrations keep their vendor order ids, case numbers and
#: report URLs here, and the drug-test routes act on whatever it holds
#: against platform-wide vendor logins. Accepted from a PATCH, it let one
#: carrier name another carrier's order, and the PATCH replaced the whole
#: dict, so adding one key dropped every reference the integration had stored.
INTEGRATION_ONLY_FIELDS = ("drug_test_notes",)


def refuse_integration_fields(data: dict[str, Any]) -> None:
    """422 naming any integration-only field present in a PATCH body."""
    sent = [field for field in INTEGRATION_ONLY_FIELDS if field in data]
    if sent:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"{', '.join(sent)} is written by the drug-test integration "
                "and cannot be set here; leave it out of the update"
            ),
        )
