"""PEV (Previous Employment Verification) service.

Orchestrates the full PEV lifecycle:
- Creating PevRequests for each EmploymentHistory entry on application submission
- Sending emails (auto and manual) backed by EsignAgreements
- Auto-retry scheduling via Celery beat
- Handling eSign agreement completion
- Voiding and re-sending after email changes
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignCategory,
    EsignSigner,
    EsignSignerRole,
    EsignSignerStatus,
    EsignTemplate,
)
from fleetmule_core.models.pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()


class PevService:
    """Orchestrates PEV (Previous Employment Verification) lifecycle."""

    # Delay (in days) between consecutive auto-attempts.
    # Index = attempts already sent. After 1st send → wait 5 days, after 2nd → wait 10 days.
    RETRY_SCHEDULE_DAYS = {1: 5, 2: 10}
    FAILED_RETRY_HOURS = 24  # Retry delay for failed email delivery

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def create_pev_requests_for_application(
        self,
        db: AsyncSession,
        driver_id: int,
        client_id: int,
    ) -> list[PevRequest]:
        """Create PevRequests for every EmploymentHistory entry.

        Called after application submission.  A PevRequest is created for
        each entry.  If the entry carries an ``employer_email`` the PEV
        email is dispatched immediately; otherwise the request is left in
        ``pending`` status until an admin provides the address.
        """
        from fleetmule_core.models.driver import Driver
        from fleetmule_core.models.driver_application import DriverApplication

        driver = await Driver.find(db, driver_id)
        if not driver:
            logger.warning("pev_create_driver_not_found", driver_id=driver_id)
            return []

        result = await db.execute(
            select(DriverApplication).where(DriverApplication.driver_id == driver_id)
        )
        application = result.scalars().first()
        if not application:
            logger.warning("pev_create_application_not_found", driver_id=driver_id)
            return []

        created: list[PevRequest] = []

        for entry in application.employment_history:
            pev_request = await self.create_pev_request_for_entry(
                db=db, entry=entry, driver_id=driver_id, client_id=client_id
            )
            if pev_request:
                created.append(pev_request)

        logger.info(
            "pev_requests_created",
            driver_id=driver_id,
            count=len(created),
        )
        return created

    async def create_pev_request_for_entry(
        self,
        db: AsyncSession,
        entry,  # EmploymentHistory
        driver_id: int,
        client_id: int,
    ) -> PevRequest | None:
        """Create a PevRequest for a single EmploymentHistory entry.

        Checks idempotency (skips if a PevRequest already exists for this
        entry).  Auto-sends the PEV email if the entry already has an
        ``employer_email``.

        Returns the created PevRequest, or None if the entry was skipped.
        """
        # Skip if a PevRequest already exists for this employment entry
        existing = await db.execute(
            select(PevRequest).where(PevRequest.employment_history_id == entry.id)
        )
        if existing.scalars().first():
            logger.info(
                "pev_create_already_exists",
                employment_history_id=entry.id,
            )
            return None

        pev_request = PevRequest(
            employment_history_id=entry.id,
            driver_id=driver_id,
            client_id=client_id,
            employer_name=entry.employer_name,
            employer_email=entry.employer_email,
            status=PevRequestStatus.pending,
        )
        await pev_request.save(db)

        logger.info(
            "pev_request_created",
            pev_request_id=pev_request.id,
            employer_name=entry.employer_name,
            has_email=bool(entry.employer_email),
        )

        if entry.employer_email:
            try:
                await self.send_pev_email(
                    db=db,
                    pev_request=pev_request,
                    method=PevAttemptMethod.auto,
                )
            except Exception:
                logger.exception(
                    "pev_create_send_failed",
                    pev_request_id=pev_request.id,
                )

        return pev_request

    async def sync_pev_request_for_entry(
        self,
        db: AsyncSession,
        entry,  # EmploymentHistory
        driver_id: int,
        client_id: int,
    ) -> None:
        """Refresh denormalized employer fields on a pending PevRequest.

        When an EmploymentHistory entry is updated (e.g. employer name or
        email changes), this helper ensures the corresponding PevRequest
        reflects those changes — but only if the request is still in
        ``pending`` status.  Rows in ``sent``, ``completed``, or ``voided``
        status are intentionally left untouched so that in-flight
        verifications remain accurate.

        If no PevRequest exists for the entry yet, one is created via
        :meth:`create_pev_request_for_entry` (idempotent fall-through).
        """
        result = await db.execute(
            select(PevRequest).where(PevRequest.employment_history_id == entry.id)
        )
        pev_request = result.scalars().first()

        if pev_request is None:
            # No row yet — delegate to the create helper (includes auto-send)
            await self.create_pev_request_for_entry(
                db=db,
                entry=entry,
                driver_id=driver_id,
                client_id=client_id,
            )
            return

        if pev_request.status != PevRequestStatus.pending:
            logger.debug(
                "pev_sync_skipped_non_pending",
                pev_request_id=pev_request.id,
                status=pev_request.status,
                employment_history_id=entry.id,
            )
            return

        changed = False
        if pev_request.employer_name != entry.employer_name:
            pev_request.employer_name = entry.employer_name
            changed = True
        if pev_request.employer_email != entry.employer_email:
            pev_request.employer_email = entry.employer_email
            changed = True

        if changed:
            await pev_request.save(db)
            logger.info(
                "pev_request_synced",
                pev_request_id=pev_request.id,
                employer_name=entry.employer_name,
                employer_email=entry.employer_email,
                employment_history_id=entry.id,
            )

    async def send_pev_email(
        self,
        db: AsyncSession,
        pev_request: PevRequest,
        method: PevAttemptMethod = PevAttemptMethod.auto,
        triggered_by_user_id: int | None = None,
    ) -> None:
        """Send a PEV email for the given request.

        Creates an EsignAgreement on first send (or when
        ``esign_agreement_id`` is None).  Logs a PevAttempt and updates
        retry scheduling after each call.
        """
        from fleetmule_core.integrations.email import get_email_service
        from fleetmule_core.models.driver import Driver
        from fleetmule_core.models.driver_application import (
            DriverApplication,
            EmploymentHistory,
        )

        # Ensure we have an email address
        if not pev_request.employer_email:
            logger.warning(
                "pev_send_no_email",
                pev_request_id=pev_request.id,
            )
            return

        # Load related objects needed to build the eSign agreement
        driver = await Driver.find(db, pev_request.driver_id)
        result = await db.execute(
            select(DriverApplication).where(
                DriverApplication.driver_id == pev_request.driver_id
            )
        )
        application = result.scalars().first()

        employment_history = None
        if pev_request.employment_history_id:
            result = await db.execute(
                select(EmploymentHistory).where(
                    EmploymentHistory.id == pev_request.employment_history_id
                )
            )
            employment_history = result.scalars().first()

        # Create eSign agreement if not already linked
        if not pev_request.esign_agreement_id:
            if driver and employment_history:
                try:
                    agreement = await self.create_esign_agreement_for_pev(
                        db=db,
                        pev_request=pev_request,
                        employment_history=employment_history,
                        driver=driver,
                        client_id=pev_request.client_id,
                        application=application,
                    )
                    pev_request.esign_agreement_id = agreement.id
                    await pev_request.save(db)
                except Exception:
                    logger.exception(
                        "pev_send_esign_create_failed",
                        pev_request_id=pev_request.id,
                    )
                    # Continue — we'll still attempt the email without a signing URL

        # Build the signing URL
        signing_url = ""
        if pev_request.esign_agreement_id:
            agreement = await EsignAgreement.find(db, pev_request.esign_agreement_id)
            if agreement and agreement.signers:
                signer = agreement.signers[0]
                signing_url = self.get_signing_url(
                    str(agreement.uuid), str(signer.token)
                )

        # Send the email
        email_service = get_email_service()
        success = False
        error_message: str | None = None

        applicant_name = (
            f"{driver.first_name} {driver.last_name}".strip() if driver else "Applicant"
        )
        company_name = pev_request.employer_name or "Previous Employer"

        try:
            email_service.send_pev_request(
                employer_email=pev_request.employer_email,
                applicant_name=applicant_name,
                previous_company_name=company_name,
                signing_url=signing_url,
            )
            success = True
            logger.info(
                "pev_email_sent",
                pev_request_id=pev_request.id,
                employer_email=pev_request.employer_email,
                method=method,
            )
        except Exception as exc:
            error_message = str(exc)
            logger.error(
                "pev_email_send_failed",
                pev_request_id=pev_request.id,
                employer_email=pev_request.employer_email,
                error=error_message,
            )

        # Log the attempt
        attempt = PevAttempt(
            pev_request_id=pev_request.id,
            email_sent_to=pev_request.employer_email,
            method=method,
            triggered_by_user_id=triggered_by_user_id,
            sent_at=datetime.now(UTC),
            success=success,
            error_message=error_message,
        )
        await attempt.save(db)

        # Update request state — only advance status/counter on successful delivery
        if success:
            pev_request.status = PevRequestStatus.sent

            if method == PevAttemptMethod.auto:
                pev_request.auto_attempts_sent += 1

                delay_days = self.RETRY_SCHEDULE_DAYS.get(
                    pev_request.auto_attempts_sent
                )
                if delay_days:
                    pev_request.next_retry_at = datetime.now(UTC) + timedelta(
                        days=delay_days
                    )
                else:
                    pev_request.next_retry_at = None
        else:
            # Failed delivery — schedule a retry without burning an attempt
            if method == PevAttemptMethod.auto:
                pev_request.next_retry_at = datetime.now(UTC) + timedelta(
                    hours=self.FAILED_RETRY_HOURS
                )

        await pev_request.save(db)

    async def create_esign_agreement_for_pev(
        self,
        db: AsyncSession,
        pev_request: PevRequest,
        employment_history,  # EmploymentHistory
        driver,  # Driver
        client_id: int,
        application=None,  # DriverApplication | None
    ) -> EsignAgreement:
        """Create an EsignAgreement from the global PEV template.

        Pre-fills sender fields from the driver's application data and
        creates a single employer signer linked to the PEV request.
        """
        from fleetmule_core.models.client import Client

        # Locate the global PEV template
        result = await db.execute(
            select(EsignTemplate).where(
                EsignTemplate.is_global == True,  # noqa: E712
                EsignTemplate.category == EsignCategory.pev,
            )
        )
        template = result.scalars().first()
        if not template:
            raise ValueError(
                "Global PEV eSign template not found. "
                "Ensure the PEV template migration has been applied."
            )

        # Load the client for the hiring company name
        client = await Client.find(db, client_id)
        hiring_company_name = client.name if client else ""

        # Build pre-filled sender field values
        field_values: dict = {
            "applicant_name": f"{driver.first_name} {driver.last_name}".strip(),
            "previous_company_name": employment_history.employer_name or "",
            "company_name": employment_history.employer_name or "",
            "hiring_company_name": hiring_company_name,
        }

        if application:
            if application.date_of_birth:
                field_values["applicant_dob"] = str(application.date_of_birth)

            ssn = application.ssn_decrypted
            if ssn and len(ssn) >= 4:
                field_values["applicant_ssn_last4"] = ssn[-4:]

            address_parts = [
                application.street_address,
                application.city,
                application.state_province,
                application.zip_postal,
            ]
            address_str = ", ".join(p for p in address_parts if p)
            if address_str:
                field_values["applicant_address"] = address_str

            if application.submitted_at:
                field_values["authorization_date"] = str(
                    application.submitted_at.date()
                )

            if application.signature_data and application.signature_data.startswith(
                "data:"
            ):
                field_values["applicant_signature_image"] = (
                    f'<img src="{application.signature_data}" '
                    f'style="max-height:56px;max-width:100%;" '
                    f'alt="Applicant Signature" />'
                )

        # Create the agreement
        agreement_name = (
            f"PEV - {employment_history.employer_name or 'Employer'} "
            f"for {driver.first_name} {driver.last_name}".strip()
        )
        agreement = EsignAgreement(
            client_id=client_id,
            template_id=template.id,
            name=agreement_name,
            entity_type=EsignAgreementEntityType.driver,
            entity_id=driver.id,
            status=EsignAgreementStatus.pending,
            field_values=field_values,
        )
        await agreement.save(db)

        # Create the employer signer
        signer = EsignSigner(
            agreement_id=agreement.id,
            name=employment_history.employer_name or "Previous Employer",
            email=pev_request.employer_email,
            role=EsignSignerRole.signer,
            order=1,
            status=EsignSignerStatus.pending,
        )
        await signer.save(db)

        # Reload relationships so callers can access .signers immediately
        await db.refresh(agreement, attribute_names=["signers"])

        logger.info(
            "pev_esign_agreement_created",
            agreement_id=agreement.id,
            pev_request_id=pev_request.id,
            employer_name=employment_history.employer_name,
        )

        return agreement

    async def handle_pev_completion(
        self,
        db: AsyncSession,
        agreement_id: int,
        *,
        commit: bool = True,
    ) -> None:
        """Mark the PevRequest completed when the eSign agreement is signed.

        This is a no-op if the agreement is not linked to any PEV request.

        When ``commit=False`` the caller is responsible for committing the
        transaction; this method uses ``db.add() + await db.flush()`` so that
        the changes are visible within the same transaction without issuing an
        intermediate COMMIT.
        """
        result = await db.execute(
            select(PevRequest).where(PevRequest.esign_agreement_id == agreement_id)
        )
        pev_request = result.scalars().first()
        if not pev_request:
            return  # Not a PEV agreement — ignore

        pev_request.status = PevRequestStatus.completed
        pev_request.completed_at = datetime.now(UTC)
        pev_request.next_retry_at = None
        if commit:
            await pev_request.save(db)
        else:
            db.add(pev_request)
            await db.flush()

        # Log candidate activity
        activity = CandidateActivity(
            driver_id=pev_request.driver_id,
            type="pev_completed",
            description=(
                f"PEV completed by {pev_request.employer_name or 'previous employer'}"
            ),
            metadata_={
                "pev_request_id": pev_request.id,
                "esign_agreement_id": agreement_id,
            },
        )
        if commit:
            await activity.save(db)
        else:
            db.add(activity)
            await db.flush()

        logger.info(
            "pev_completed",
            pev_request_id=pev_request.id,
            driver_id=pev_request.driver_id,
            agreement_id=agreement_id,
        )

    async def handle_employment_entry_deletion(
        self,
        db: AsyncSession,
        employment_history_id: int,
    ) -> None:
        """Delete the linked PevRequest if it is still pending.

        Called before an EmploymentHistory entry is deleted so that any
        associated PevRequest that has not yet been acted on is removed.
        Rows in ``sent``, ``completed``, or ``voided`` status are left
        untouched; the ``ondelete="SET NULL"`` FK constraint on
        ``PevRequest.employment_history_id`` will naturally set that column
        to NULL when the EmploymentHistory row is subsequently deleted.

        PevAttempt rows will cascade away automatically via the
        ``"all, delete-orphan"`` relationship on ``PevRequest.attempts``.
        """
        result = await db.execute(
            select(PevRequest).where(
                PevRequest.employment_history_id == employment_history_id
            )
        )
        pev_request = result.scalars().first()
        if pev_request is None:
            return

        if pev_request.status != PevRequestStatus.pending:
            logger.debug(
                "pev_delete_skipped_non_pending",
                pev_request_id=pev_request.id,
                status=pev_request.status,
                employment_history_id=employment_history_id,
            )
            return

        pev_request_id = pev_request.id
        await db.delete(pev_request)
        await db.flush()
        logger.info(
            "pev_request_deleted_on_entry_removal",
            pev_request_id=pev_request_id,
            employment_history_id=employment_history_id,
        )

    async def process_retries(self, db: AsyncSession) -> int:
        """Process all due auto-retries.

        Called by a Celery beat task every 5 minutes.  Returns the number
        of retries that were attempted.
        """
        now = datetime.now(UTC)
        result = await db.execute(
            select(PevRequest).where(
                PevRequest.status == PevRequestStatus.sent,
                PevRequest.auto_attempts_sent < PevRequest.max_auto_attempts,
                PevRequest.next_retry_at != None,  # noqa: E711
                PevRequest.next_retry_at <= now,
            )
        )
        due_requests = result.scalars().all()

        count = 0
        for pev_request in due_requests:
            try:
                await self.send_pev_email(
                    db=db,
                    pev_request=pev_request,
                    method=PevAttemptMethod.auto,
                )
                count += 1
            except Exception:
                logger.exception(
                    "pev_retry_failed",
                    pev_request_id=pev_request.id,
                )

        if count:
            logger.info("pev_retries_processed", count=count)

        return count

    async def void_and_resend(
        self,
        db: AsyncSession,
        pev_request: PevRequest,
        new_email: str | None = None,
        triggered_by_user_id: int | None = None,
    ) -> None:
        """Void the existing eSign agreement and send a fresh one.

        Used by admins when the employer email must be corrected.
        """
        if pev_request.esign_agreement_id:
            agreement = await EsignAgreement.find(db, pev_request.esign_agreement_id)
            if agreement:
                agreement.status = EsignAgreementStatus.voided
                await agreement.save(db)
                logger.info(
                    "pev_esign_voided",
                    agreement_id=agreement.id,
                    pev_request_id=pev_request.id,
                )

            pev_request.esign_agreement_id = None

        if new_email:
            pev_request.employer_email = new_email

        # Reset retry counter for a fresh cycle after voiding
        pev_request.auto_attempts_sent = 0
        pev_request.next_retry_at = None
        pev_request.status = PevRequestStatus.pending

        await pev_request.save(db)

        await self.send_pev_email(
            db=db,
            pev_request=pev_request,
            method=PevAttemptMethod.manual,
            triggered_by_user_id=triggered_by_user_id,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def get_signing_url(self, agreement_uuid: str, signer_token: str) -> str:
        """Build the public signing URL for the employer."""
        from src.settings.settings import get_settings

        settings = get_settings()
        base_url = (
            getattr(settings, "FRONTEND_BASE_URL", "") or "https://app.fleetmule.com"
        )
        return f"{base_url}/sign/{agreement_uuid}/{signer_token}"


# Module-level singleton
pev_service = PevService()
