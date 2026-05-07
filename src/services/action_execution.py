"""Service that executes confirmed actions from the action confirmation store.

This module is the single point of execution for all action types that go
through the agent confirmation flow (MVR, PSP, Clearinghouse, agreement send).
It is called by the confirmation API endpoints after the user approves an
action.
"""

from __future__ import annotations

from typing import Any

import structlog
from fleetmule_core.models.user import User
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger(__name__)


async def execute_confirmed_action(
    db: AsyncSession,
    user: User,
    confirmation: Any,  # PendingConfirmation from confirmation_store
) -> str:
    """Execute a confirmed action and return a human-readable result string.

    Dispatches to the appropriate private handler based on
    ``confirmation.action_type``.

    Args:
        db: Async database session.
        user: The authenticated user who confirmed the action.
        confirmation: A ``PendingConfirmation`` from the confirmation store.

    Returns:
        A human-readable result string describing what was executed.

    Raises:
        ValueError: When the action_type is unknown.
        HTTPException-compatible errors may propagate from service calls.
    """
    action_type = str(confirmation.action_type)
    payload: dict[str, Any] = confirmation.payload
    client_id: int = confirmation.client_id

    logger.info(
        "action_execution.start",
        action_type=action_type,
        confirmation_id=confirmation.id,
        client_id=client_id,
        user_id=user.id,
    )

    if action_type == "mvr":
        return await _execute_mvr(db, user, client_id, payload)
    elif action_type == "psp":
        return await _execute_psp(db, user, client_id, payload)
    elif action_type == "clearinghouse":
        return await _execute_clearinghouse(db, user, client_id, payload)
    elif action_type == "agreement_send":
        return await _execute_agreement_send(db, client_id, payload)
    else:
        raise ValueError(f"Unknown action type: {action_type}")


async def _execute_mvr(
    db: AsyncSession,
    user: User,
    client_id: int,
    payload: dict[str, Any],
) -> str:
    """Initiate an MVR check for the candidate in the payload."""
    from fleetmule_core.services import hiring_service

    candidate_id = payload.get("candidate_id")
    if candidate_id is None:
        raise ValueError("Missing candidate_id in confirmation payload")
    candidate = await hiring_service.find_by_id_for_client(db, candidate_id, client_id)

    await hiring_service.run_mvr(
        db,
        actor=user,
        client_id=client_id,
        candidate=candidate,
    )
    await db.commit()

    logger.info(
        "action_execution.mvr_initiated",
        candidate_id=candidate_id,
        client_id=client_id,
        user_id=user.id,
    )
    return f"MVR check initiated for {candidate.first_name} {candidate.last_name}"


async def _execute_psp(
    db: AsyncSession,
    user: User,
    client_id: int,
    payload: dict[str, Any],
) -> str:
    """Initiate a PSP check for the candidate in the payload."""
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.services import hiring_service

    candidate_id = payload.get("candidate_id")
    if candidate_id is None:
        raise ValueError("Missing candidate_id in confirmation payload")
    candidate = await hiring_service.find_by_id_for_client(db, candidate_id, client_id)
    client_obj = await Client.find(db, client_id)

    dot_number: str | None = payload.get("dot_number") or (
        client_obj.usdot_number if client_obj else None
    )

    await hiring_service.run_psp(
        db,
        actor=user,
        client_id=client_id,
        candidate=candidate,
        dot_number=dot_number,
    )
    await db.commit()

    logger.info(
        "action_execution.psp_initiated",
        candidate_id=candidate_id,
        client_id=client_id,
        user_id=user.id,
    )
    return f"PSP check initiated for {candidate.first_name} {candidate.last_name}"


async def _execute_clearinghouse(
    db: AsyncSession,
    user: User,
    client_id: int,
    payload: dict[str, Any],
) -> str:
    """Dispatch a Clearinghouse check for the candidate in the payload."""
    from fleetmule_core.models.driver import ClearinghouseQueryType
    from fleetmule_core.services import hiring_service

    candidate_id = payload.get("candidate_id")
    if candidate_id is None:
        raise ValueError("Missing candidate_id in confirmation payload")
    query_type_str = payload.get("query_type")
    if query_type_str is None:
        raise ValueError("Missing query_type in confirmation payload")

    candidate = await hiring_service.find_by_id_for_client(db, candidate_id, client_id)
    query_type = ClearinghouseQueryType(query_type_str)

    await hiring_service.dispatch_clearinghouse_check(
        db,
        actor=user,
        client_id=client_id,
        candidate=candidate,
        query_type=query_type,
    )
    await db.commit()

    logger.info(
        "action_execution.clearinghouse_dispatched",
        candidate_id=candidate_id,
        query_type=query_type_str,
        client_id=client_id,
        user_id=user.id,
    )
    return (
        f"Clearinghouse {query_type_str} query dispatched for "
        f"{candidate.first_name} {candidate.last_name}"
    )


async def _execute_agreement_send(
    db: AsyncSession,
    client_id: int,
    payload: dict[str, Any],
) -> str:
    """Send the signing link email for an existing agreement or package.

    Replicates the email-sending logic from the esign create_agreement and
    create_package endpoints — agreement/package rows already exist, we only
    need to (re)send the notification email and record an email_sent event.
    """
    from fleetmule_core.integrations.email import get_email_service
    from fleetmule_core.models.esign import (
        EsignAgreement,
        EsignEvent,
        EsignEventType,
        EsignPackage,
        EsignSigner,
        EsignTemplate,
    )
    from sqlmodel import select

    from src.settings import get_settings
    from src.utils.email_compat import idem_kwargs

    settings = get_settings()
    email_service = get_email_service()
    frontend_base_url = settings.FRONTEND_BASE_URL.rstrip("/")

    agreement_id: int | None = payload.get("agreement_id")
    package_id: int | None = payload.get("package_id")

    if agreement_id:
        # ── Single agreement flow ──────────────────────────────────────────────
        agreement = await EsignAgreement.find(db, agreement_id)
        if agreement is None or agreement.client_id != client_id:
            raise ValueError(
                f"Agreement {agreement_id} not found for client {client_id}"
            )

        signers = agreement.signers or []
        if not signers:
            # Try loading signers via query if relationship not loaded
            result = await db.exec(
                select(EsignSigner).where(EsignSigner.agreement_id == agreement.id)
            )
            signers = list(result.all())

        if not signers:
            raise ValueError(
                f"Agreement {agreement_id} has no signers — cannot send link"
            )

        first_signer = sorted(signers, key=lambda s: s.order or 0)[0]
        template = await EsignTemplate.find(db, agreement.template_id)
        agreement_title = template.name if template else "Document"

        signing_url = f"{frontend_base_url}/sign/{agreement.uuid}/{first_signer.token}"

        email_service.send_esign_request(
            signer_name=first_signer.name,
            signer_email=first_signer.email,
            agreement_title=agreement_title,
            signing_url=signing_url,
            **idem_kwargs(f"esign:agr:{agreement.id}:sgn:{first_signer.id}:confirm"),
        )

        email_event = EsignEvent(
            agreement_id=agreement.id,
            type=EsignEventType.email_sent,
            description=(
                f"Signing link sent to {first_signer.name} ({first_signer.email})"
                " via agent confirmation"
            ),
        )
        await email_event.save(db)
        await db.commit()

        logger.info(
            "action_execution.agreement_send_complete",
            agreement_id=agreement_id,
            signer_email=first_signer.email,
            client_id=client_id,
        )
        return (
            f"Signing link sent to {first_signer.name} ({first_signer.email}) "
            f"for '{agreement_title}'"
        )

    elif package_id:
        # ── Package flow ───────────────────────────────────────────────────────
        package = await EsignPackage.find(db, package_id)
        if package is None or package.client_id != client_id:
            raise ValueError(f"Package {package_id} not found for client {client_id}")

        signing_url = (
            f"{frontend_base_url}/sign/package/{package.uuid}/{package.signer_token}"
        )

        # Gather template names for the email
        pkg_agreements_result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.package_id == package.id)
        )
        pkg_agreements = list(pkg_agreements_result.all())
        template_names: list[str] = []
        for agr in pkg_agreements:
            tmpl = await EsignTemplate.find(db, agr.template_id)
            template_names.append(tmpl.name if tmpl else "Document")

        email_service.send_esign_package_request(
            signer_name=package.signer_name,
            signer_email=package.signer_email,
            package_name=package.name,
            document_count=len(pkg_agreements),
            document_names=template_names,
            signing_url=signing_url,
            **idem_kwargs(f"esign:pkg:{package.id}:confirm"),
        )

        # Record email_sent event for each agreement in the package
        for pkg_agr in pkg_agreements:
            email_event = EsignEvent(
                agreement_id=pkg_agr.id,
                type=EsignEventType.email_sent,
                description=(
                    f"Package signing link sent to {package.signer_email}"
                    " via agent confirmation"
                ),
            )
            await email_event.save(db)

        await db.commit()

        logger.info(
            "action_execution.package_send_complete",
            package_id=package_id,
            signer_email=package.signer_email,
            client_id=client_id,
        )
        return (
            f"Signing link sent to {package.signer_name} ({package.signer_email}) "
            f"for package '{package.name}'"
        )
    else:
        raise ValueError(
            "agreement_send payload must contain either agreement_id or package_id"
        )
