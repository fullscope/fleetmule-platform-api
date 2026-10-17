import asyncio
import functools
import secrets
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from importlib.util import find_spec
from typing import Annotated, Any, Never

import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import Response
from fleetmule_core.constants.required_documents import (
    MVR_REPORT_DOC_TYPE,
    PSP_REPORT_DOC_TYPE,
)
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.db.utils import PERSON_SEARCH_DESCRIPTION
from fleetmule_core.exceptions import Conflict as DomainConflict
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import PermissionDenied as DomainPermissionDenied
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.datatruck.datatruck_service import (
    get_datatruck_service,
)
from fleetmule_core.integrations.sms import (
    SmsAuthenticationError,
    SmsDeliveryError,
    SmsInvalidNumberError,
    SmsNotConfiguredError,
    get_sms_service,
)
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.driver import (
    ClearinghouseQueryType,
    ClearinghouseSubmissionStatus,
    Driver,
    DriverStatus,
    DriverType,
    DrivingMode,
)
from fleetmule_core.models.driver_application import (
    Accident,
    AddressHistory,
    DrivingExperience,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from fleetmule_core.models.insurance_notification import (
    InsuranceNotification,
    InsuranceResponse,
)
from fleetmule_core.models.pev import PevRequest
from fleetmule_core.models.task import Task
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.schemas.candidate_readiness import CandidateReadiness
from fleetmule_core.services import (
    candidate_readiness_service,
    client_service,
    datatruck_sync_service,
    driver_archive,
    driver_service,
    hiring_service,
)
from pydantic import ValidationError
from sqlalchemy import and_, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession as SQLModelAsyncSession
from starlette.responses import JSONResponse, StreamingResponse

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    CandidateDep,
    ClientDep,
    CurrentUser,
    SettingsDep,
    get_uc_dispatcher,
)
from src.api.v1.agent_person_fields import (
    PROTECTED_APPLICATION_FIELDS,
    application_server_owned,
    person_params,
    person_server_owned,
)
from src.api.v1.pagination import (
    FleetPage,
    apply_sorting,
    paginate,
    sort_params_for,
)
from src.api.v1.person_date_params import (
    LICENSE_ISSUE_DATE_COLUMN,
    PersonDateRangeParams,
)
from src.api.v1.resource_tag_params import TagFilterParams, attach_tags
from src.deps.rbac import require_carrier_permission
from src.schemas.application_link import ApplicationLinkRead, ApplicationLinkUpdate
from src.schemas.billing import BalanceAlert
from src.schemas.candidate import (
    AccuSourceDrugOrderBody,
    AccuSourceDrugOrderResponse,
    AccuSourceDrugPrefillResponse,
    AccuSourceMvrOrderBody,
    AccuSourceMvrOrderResponse,
    AccuSourceMvrPrefillResponse,
    AccuSourceTrackingResponse,
    AdvanceResult,
    AiReviewAcceptedResponse,
    CandidateDetailRead,
    CandidateTransferRequest,
    CdlDocumentItem,
    CdlReviewUpdate,
    ClearinghouseQueryRequest,
    ClearinghouseTaskStatusResponse,
    DatatruckHireResult,
    DrugTestResultRequest,
    DrugTestScheduleRequest,
    HiringFlagCreate,
    HiringFlagRead,
    I3ScreenDrugOrderBody,
    I3ScreenDrugOrderResponse,
    I3ScreenDrugPrefillResponse,
    I3ScreenScheduleBody,
    I3ScreenScheduleResponse,
    I3ScreenSiteHoursItem,
    I3ScreenSiteItem,
    I3ScreenSiteListResponse,
    I3ScreenSiteSearchBody,
    InsuranceNotificationRead,
    InsuranceNotificationResponseRequest,
    InsuranceResponseRead,
    MarkStepCompleteRequest,
    MedStopBillingAddressItem,
    MedStopBillingAddressListResponse,
    MedStopCancelTestRequestBody,
    MedStopCancelTestRequestResponse,
    MedStopCreateTestRequestBody,
    MedStopCreateTestRequestResponse,
    MedStopFindApplicantResponse,
    MedStopLocationDetailResponse,
    MedStopLocationHoursRow,
    MedStopLocationItem,
    MedStopLocationSearchRequest,
    MedStopLocationSearchResponse,
    MedStopLoginTestResponse,
    MedStopRegisterApplicantRequest,
    MedStopRegisterApplicantResponse,
    MedStopRegistrationPrefillResponse,
    MedStopSchedulePrefillRequest,
    MedStopSchedulePrefillResponse,
    MedStopTrackingEvent,
    MedStopTrackingOutcome,
    MedStopTrackingResponse,
    MedStopTrackingStep,
    MedStopZipLookupRequest,
    MedStopZipLookupResponse,
    OrientationResultRequest,
    OrientationScheduleRequest,
    QuestCollectionSiteItem,
    QuestCollectionSiteListResponse,
    QuestDrugOrderBody,
    QuestDrugOrderResponse,
    QuestDrugPrefillResponse,
    QuestUiUrlResponse,
    RejectApplicationRequest,
    RoadTestResultRequest,
    RoadTestScheduleRequest,
    ScreeningReviewResponse,
    SendApplicationRequest,
    SendApplicationResponse,
    SendConsentsRequest,
    SendConsentsResponse,
    SendInsuranceNotificationRequest,
    SendSmsRequest,
    StageUpdate,
    VerificationResult,
    WithdrawRequest,
)
from src.schemas.driver import (
    CandidateListItem,
    CDLScanResult,
    DriverCreate,
    DriverRead,
    DriverUpdate,
    PossibleDuplicateRead,
    ScreeningRunResult,
)
from src.schemas.driver_application import (
    AccidentCreate,
    AddressHistoryCreate,
    DriverApplicationRead,
    DriverApplicationUpdate,
    DrivingExperienceCreate,
    EmploymentHistoryCreate,
    EmploymentHistoryRead,
    PspPevAddEmployerRequest,
    PspPevAddEmployerResponse,
    PspPevComparisonStatusRead,
    UnemploymentPeriodCreate,
    ViolationCreate,
)
from src.services import attribution_read, duplicate_read
from src.services.application_progress import persist_progress as _persist_progress
from src.services.archive_fields import fill_archive_fields, fill_archive_fields_on
from src.settings.settings import get_settings
from src.utils.address import build_client_full_address
from src.utils.filenames import is_inline_unsafe
from src.utils.integration_fields import refuse_integration_fields
from src.utils.person_name import user_display_name
from src.utils.recruiter import resolve_recruiter_assignment
from src.utils.uploads import read_upload, require_scannable

# Pin-window guard (see api.py's _SCREENING_ACCOUNTS_IN_CORE): the StarPoint
# package arrives with a later fleetmule-core release. Importing it
# unconditionally inside a route body would 500 *every* provider's
# ``run-mvr`` until the pin bump lands, so the exception type is resolved
# once here and the ``except`` clauses below use a tuple that is empty when
# the package is absent.
_STARPOINT_IN_CORE = find_spec("fleetmule_core.integrations.starpoint") is not None
if _STARPOINT_IN_CORE:
    from fleetmule_core.integrations.starpoint.failures import (
        StarpointOperationError as _StarpointOperationError,
    )

    _STARPOINT_ERRORS: tuple[type[Exception], ...] = (_StarpointOperationError,)
else:  # pragma: no cover - exercised only at a pre-StarPoint core pin
    _STARPOINT_ERRORS = ()

# Pin-window guard: ``ACCUSOURCE_MESSAGE_PREFIX`` arrives with a later
# fleetmule-core release than the tag pinned in pyproject.toml. Importing it
# unconditionally would fail at module import and take the whole app down until
# the pin bump lands. It is a plain marker string, so the literal is a faithful
# fallback — delete this block once the bump lands.
try:
    from fleetmule_core.integrations.accusource import ACCUSOURCE_MESSAGE_PREFIX
except ImportError:  # pragma: no cover - only at a pre-prefix core pin
    ACCUSOURCE_MESSAGE_PREFIX = "AccuSource: "

# Pin-window guard: the licence-against-CDL check (ENG-952) arrives with a
# later fleetmule-core release. Until the pin carries it no order is checked —
# exactly today's behaviour — and ``confirm_license_number`` is accepted with
# nothing to confirm.
_LICENSE_CHECK_IN_CORE = (
    find_spec("fleetmule_core.services.screening_license_check") is not None
)
if _LICENSE_CHECK_IN_CORE:
    from fleetmule_core.services.screening_license_check import (
        LicenseMismatchError as _LicenseMismatchError,
    )
    from fleetmule_core.services.screening_license_check import (
        verify_license_against_cdl as _verify_license_against_cdl,
    )

    _LICENSE_MISMATCH_ERRORS: tuple[type[Exception], ...] = (_LicenseMismatchError,)
    try:
        from fleetmule_core.services.screening_license_check import (
            record_license_refusal as _record_license_refusal,
        )
    except ImportError:  # pragma: no cover - core with the check, without H-062
        _record_license_refusal = None
else:  # pragma: no cover - exercised only at a pre-check core pin
    _LICENSE_MISMATCH_ERRORS = ()
    _record_license_refusal = None


def _license_confirmation(confirmed: bool) -> dict[str, bool]:
    """The ``license_confirmed`` keyword for a core order function, when the
    pinned core takes one."""
    return {"license_confirmed": confirmed} if _LICENSE_CHECK_IN_CORE else {}


async def _raise_license_mismatch(
    exc: Exception,
    *,
    db: AsyncSession,
    candidate: Any,
    actor: Any,
    screening_type: str,
    provider: str | None = None,
) -> Never:
    """409 naming both numbers, so a caller can ask a human which is right
    and order again with ``confirm_license_number=true``.

    The refusal is first recorded as a ``screening_order_refused`` domain event
    (event catalog H-062) - its own outcome, not an order failure. This route
    answers 409 and the request's session is closed without a commit, which
    would roll the event back with the refused order, so it is committed here -
    in a dedicated short-lived session on the request session's bind, never by
    committing the request session itself. Committing that one would also commit
    anything else the request had flushed before the check ran, and answer 409
    over it. Best-effort: a failure to record never changes the answer.
    """
    if _record_license_refusal is not None:
        try:
            client_id = candidate.client_id
            driver_id = candidate.id
            name = f"{candidate.first_name} {candidate.last_name or ''}".strip()
            actor_id = getattr(actor, "id", None)
            # Own session and transaction: only the event is committed.
            async with SQLModelAsyncSession(
                bind=db.bind, expire_on_commit=False
            ) as event_db:
                await _record_license_refusal(
                    event_db,
                    error=exc,
                    client_id=client_id,
                    driver_id=driver_id,
                    screening_type=screening_type,
                    provider=provider,
                    actor_user_id=actor_id,
                    entity_name=name or None,
                )
                await event_db.commit()
        except Exception:
            logger.exception(
                "license_refusal_event_failed",
                candidate_id=getattr(candidate, "id", None),
            )
    raise HTTPException(
        status_code=409,
        detail={
            "code": "license_mismatch",
            "message": str(exc),
            # The number the order would have sent, and whether it came from
            # the record or from an order form's override.
            "ordered_license_number": getattr(exc, "ordered_license_number", None),
            "from_record": getattr(exc, "from_record", None),
            "cdl_license_number": getattr(exc, "cdl_license_number", None),
            "cdl_document_id": getattr(exc, "cdl_document_id", None),
        },
    ) from exc


ConfirmLicenseNumber = Annotated[
    bool,
    Query(
        description=(
            "Order even though the license number ordered on differs from the "
            "CDL on file. Set only after a person has confirmed that number is "
            "the right one."
        ),
    ),
]

router = APIRouter()
internal_router = APIRouter()
# Separate from ``internal_router`` so it can be mounted without an
# ``agent:*`` tag. These routes answer with a file, which is not a tool
# result: a model has no way to pass one on, and the tag is what would offer
# it as something to call. The web app downloads them exactly as before.
export_router = APIRouter()
# ``create_medstop_test_request``: the legacy spelling of
# ``order_medstop_drug_test``, kept for the web app and mounted with no
# ``agent:*`` tag. Tagged, it was a second PAID order tool for one action and
# a model choosing between the two could pick the old one (CA-01).
legacy_router = APIRouter()
logger = structlog.get_logger(__name__)


def _raise_domain_error(exc: DomainValidationError) -> Never:
    """Convert a DomainValidationError into the appropriate HTTPException.

    Mapping:
    - vendor-relayed AccuSource text → 400 (bad request)
    - "Please wait" → 429 (rate limit)
    - "not configured" → 503 (service unavailable)
    - everything else → 400 (bad request)
    """
    msg = str(exc)
    # The substring heuristics below were written for our own wording, and
    # ``format_accusource_error`` now relays upstream prose verbatim. An
    # AccuSource sentence reading "Service not configured for this company"
    # is a rejected request, not this service being unavailable, and the 429
    # branch would hand the UI an object where it expects a string.
    if msg.startswith(ACCUSOURCE_MESSAGE_PREFIX):
        raise HTTPException(status_code=400, detail=msg) from exc
    if "Please wait" in msg:
        raise HTTPException(status_code=429, detail={"error_message": msg}) from exc
    if "not configured" in msg:
        raise HTTPException(status_code=503, detail=msg) from exc
    raise HTTPException(status_code=400, detail=msg) from exc


def _invalid_sms_number(candidate: Driver, exc: Exception) -> HTTPException:
    """The 422 for a text the provider refused to send to this number."""
    phone = candidate.phone or "unknown"
    error = HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=(
            f"SMS could not be sent — the phone number {phone} appears to be "
            "invalid. Please update the candidate's phone number."
        ),
    )
    error.__cause__ = exc
    return error


# What a carrier is told to do about a ``geo_blocked`` failure. Core's own
# suggested action for it ("Set APP_STARPOINT__PROXY_URL to a US-based
# outbound proxy.") is an instruction to whoever runs this deployment: a
# carrier can do nothing with it, and an env-var name is not something a
# customer should ever read. The operator half stays in the warning log.
_STARPOINT_GEO_BLOCKED_ACTION = "Contact Fleetmule support."


def _starpoint_error_detail(summary: Any) -> dict[str, str]:
    """``{"code", "message"}`` for a StarPoint failure, the shape every
    status ``_raise_starpoint_operation_error`` answers with.

    ``code`` is core's category verbatim, so a client can tell
    ``already_in_flight`` (a double tap — harmless) from
    ``order_outcome_unknown`` (an order may have been placed and charged)
    without reading prose — before this, all three 409s were one string and
    the web client could only say "already in flight" for every one.
    ``message`` is the portal-facing sentence with the suggested action
    folded in, because the action is usually the half that says what to do.
    The same shape as ``_raise_license_mismatch``'s 409, and the web
    ``request()`` helper already shows ``detail.message`` when detail is an
    object.
    """
    action = summary.suggested_action
    if summary.category == "geo_blocked":
        action = _STARPOINT_GEO_BLOCKED_ACTION
    # ``detail`` is required on the summary, but the warning log already
    # guards it with ``or ""``; fall back to the title rather than answer
    # with a message that is only the action.
    message = summary.detail or summary.title or ""
    if action:
        message = f"{message} {action}" if message else action
    return {"code": summary.category, "message": message}


def _raise_starpoint_operation_error(exc: Exception) -> Never:
    """Map a ``StarpointOperationError`` onto an HTTP response.

    Mirrors ``screening_accounts.py``'s login-failure category handling for
    the categories that can surface mid-order: a login hiccup, a rejected
    wizard field, or the portal itself being unavailable.

    Every status answers ``detail={"code": <category>, "message": <text>}``
    (see ``_starpoint_error_detail``): 429 ``login_cooldown`` (with
    ``Retry-After`` when core knows it); 400 ``invalid_credentials`` /
    ``validation_error`` / ``order_not_found``; 409 ``already_ordered`` /
    ``order_outcome_unknown`` / ``already_in_flight``; 502 for every other
    category, including ones a newer core adds, such as
    ``portal_error_page``. ``message`` carries the suggested action for every
    status — it used to be folded in for the 409s only, so a 400 telling the
    carrier to fix their saved login dropped the half that said so —
    except ``geo_blocked``'s, which is an operator instruction and is
    replaced with "Contact Fleetmule support.".

    The Redis-claim / <24h-reorder refusal (category ``already_in_flight``)
    and the two "something may already exist on the portal" categories
    (``already_ordered``, ``order_outcome_unknown``) all render as 409 — the
    web client shows 409/429 as a warning, never a red "failed" toast, which
    is what a double-tapped button or a retried request deserves. They are
    not the same warning, which is what ``code`` is for:
    ``order_outcome_unknown`` means the order may have gone through and been
    charged. There is no substring match on ``summary.detail`` for any of
    this any more: a caller (``hiring_service.order_starpoint_mvr`` /
    ``run_mvr``) that wants 409 must raise ``StarpointOperationError`` with
    the right category, not a ``DomainValidationError`` whose message
    happens to say the right words.
    """
    summary = exc.summary
    # The HTTP status alone is what the access log keeps; the portal's own
    # words and our category are what a support engineer needs afterwards.
    # ``suggested_action`` is logged as core wrote it: for ``geo_blocked`` it
    # is the operator's fix, which the response no longer carries.
    logger.warning(
        "starpoint_operation_failed",
        category=summary.category,
        title=summary.title,
        detail=(summary.detail or "")[:300],
        suggested_action=summary.suggested_action,
        evidence=summary.evidence,
    )
    detail = _starpoint_error_detail(summary)
    if summary.category == "login_cooldown":
        retry_after = (summary.evidence or {}).get("retry_after_seconds")
        headers = {"Retry-After": str(retry_after)} if retry_after else None
        raise HTTPException(status_code=429, detail=detail, headers=headers) from exc
    if summary.category in (
        "invalid_credentials",
        "validation_error",
        "order_not_found",
    ):
        raise HTTPException(status_code=400, detail=detail) from exc
    if summary.category in (
        "already_ordered",
        "order_outcome_unknown",
        "already_in_flight",
    ):
        # A conflict with an order that exists (or may exist) on the portal,
        # or one this request refused to even ask the portal about — the
        # operator must look before anyone re-orders; never a gateway error.
        raise HTTPException(status_code=409, detail=detail) from exc
    raise HTTPException(status_code=502, detail=detail) from exc


async def _record_starpoint_order_failure(
    db: Any, exc: Exception, candidate: Any, actor_id: int
) -> None:
    """Record ``screening_order_failed`` for a Starpoint order the portal broke.

    Only the categories that mean "the order did not go through": the portal
    unavailable (the 502 below) and rejected credentials. A 429 cooldown, a 409
    (already ordered / in flight / outcome unknown) and a 400 input problem are
    the caller's to act on and are not failed orders - recording a double-tap as
    a failure would open a task telling a recruiter to re-run an order that is
    in flight.
    """
    category = getattr(getattr(exc, "summary", None), "category", None)
    not_failures = {
        "login_cooldown",
        "validation_error",
        "order_not_found",
        "already_ordered",
        "order_outcome_unknown",
        "already_in_flight",
    }
    if category in not_failures:
        return
    from src.services.order_failure_events import record_order_failed

    client_id, driver_id = candidate.client_id, candidate.id
    name = f"{candidate.first_name or ''} {candidate.last_name or ''}".strip()

    class _Ref:
        pass

    ref = _Ref()
    ref.client_id, ref.id, ref.first_name, ref.last_name = (
        client_id,
        driver_id,
        name,
        None,
    )
    await db.rollback()
    await record_order_failed(
        db,
        ref,
        screening_type="mvr",
        reason_code=(
            "provider_not_configured"
            if category == "invalid_credentials"
            else "provider_error"
        ),
        provider="starpoint",
        actor_user_id=actor_id,
    )


def _starpoint_redis_client() -> Any | None:
    """Async Redis client for StarPoint's cookie cache / login-cooldown
    breaker, or ``None`` when Redis is not configured — mirrors
    ``screening_accounts.py``'s helper of the same shape. That module builds
    a raw ``StarpointClient`` directly for a one-off test login;
    ``build_starpoint_mvr_service`` wants the same async client for its own
    cookie cache.

    Bounded with a socket timeout so a broken Redis never turns an MVR order
    into a hung request — the caller is responsible for ``aclose()``-ing the
    returned client once the portal work it backs is done."""
    settings = get_settings()
    if not settings.REDIS_URL:
        return None
    from redis.asyncio import Redis

    return Redis.from_url(
        settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5
    )


def _starpoint_capsolver_api_key() -> str:
    """StarPoint's CapSolver key lives in fm-api settings (per-deployment,
    not per-carrier) — core cannot read it, so every caller of
    ``build_starpoint_mvr_service`` passes it through explicitly."""
    return get_settings().CAPSOLVER_API_KEY.get_secret_value().strip()


async def _debit_screening(
    db: AsyncSession,
    *,
    client_id: int,
    candidate,
    kind: str,
    actor,
    reference: str | None = None,
) -> BalanceAlert | None:
    """Debit the carrier-owner's prepaid balance for a screening run.

    The balance is allowed to go negative — this never blocks the screening,
    and any failure here is logged but swallowed so a billing hiccup can't break
    a compliance operation.  ``kind`` is ``"mvr"``, ``"psp"``, or ``"ch"``
    (Clearinghouse limited query).

    Returns a :class:`BalanceAlert` when the debit left the owner's balance
    negative (so the caller can surface it inline to the actor), otherwise
    ``None``.  ``can_topup`` is set only when *actor* is the billing owner whose
    balance was debited; non-owner members instead get a "Notify owner" button.
    """
    from fleetmule_core.models.billing import LedgerEntryType  # noqa: PLC0415
    from fleetmule_core.services.billing import balance_service  # noqa: PLC0415

    from src.core.billing_constants import (  # noqa: PLC0415
        CH_PRICE_CENTS,
        PSP_PRICE_CENTS,
        mvr_price_cents,
    )

    # MVR is priced per state (state MVRcheck price + flat TazWorks fee), so its
    # amount is computed from the driver's license state at order time. PSP/CH
    # are flat platform constants.
    mvr_state = (candidate.license_state or "").strip().upper()[:2]
    mvr_label = f"MVR screening ({mvr_state})" if mvr_state else "MVR screening"
    _PRICING = {
        "mvr": (
            mvr_price_cents(candidate.license_state),
            LedgerEntryType.mvr,
            mvr_label,
        ),
        "psp": (PSP_PRICE_CENTS, LedgerEntryType.psp, "PSP screening"),
        "ch": (
            CH_PRICE_CENTS,
            LedgerEntryType.clearinghouse,
            "Clearinghouse limited query",
        ),
    }

    try:
        if kind not in _PRICING:
            logger.warning("screening_debit_unknown_kind", kind=kind)
            return None
        amount_cents, entry_type, label = _PRICING[kind]
        if amount_cents <= 0:
            return None

        owner = await balance_service.resolve_billing_owner(db, client_id)
        if owner is None:
            logger.warning("screening_debit_no_owner", client_id=client_id, kind=kind)
            return None

        name = (
            " ".join(
                p for p in [candidate.first_name, candidate.last_name] if p
            ).strip()
            or f"driver #{candidate.id}"
        )
        entry = await balance_service.debit(
            db,
            owner.id,
            amount_cents,
            entry_type=entry_type,
            description=f"{label} for {name}",
            carrier_id=client_id,
            driver_id=candidate.id,
            reference=reference,
            created_by=actor.id,
        )

        # Auto top-up: if the owner has it configured and this debit dropped them
        # to/below their threshold, charge their saved card off-session now so
        # the balance is restored before we evaluate delinquency or alert anyone.
        effective_balance = entry.balance_after_cents
        from src.services import billing_service  # noqa: PLC0415

        auto = await billing_service.maybe_trigger_auto_topup(
            db, owner.id, actor_id=actor.id
        )
        if auto is not None:
            refreshed = await balance_service.get_account(db, owner.id)
            if refreshed is not None:
                effective_balance = refreshed.balance_cents

        # Re-evaluate the owner's delinquency step now that the balance moved.
        # (Crossing into negative advances Active → Grace, which fires the
        # owner's in-app + email "add funds" alert with a /settings/balance link.
        # A successful auto top-up restores Active via finalize_topup_succeeded.)
        from fleetmule_core.services.billing import (  # noqa: PLC0415
            delinquency_service,
        )

        await delinquency_service.evaluate_for_owner(db, owner.id)

        if effective_balance < 0:
            return BalanceAlert(
                balance_cents=effective_balance,
                is_negative=True,
                # Only the billing owner whose balance was debited can top it up;
                # everyone else gets a "Notify owner" button instead.
                can_topup=(actor.id == owner.id),
            )
        return None
    except Exception:
        logger.warning(
            "screening_debit_failed",
            client_id=client_id,
            candidate_id=getattr(candidate, "id", None),
            kind=kind,
            exc_info=True,
        )
        return None


async def ensure_can_charge(db: AsyncSession, client_id: int) -> None:
    """Block paid screenings when the carrier-owner is in a restricted step.

    Resolves *this carrier's* billing owner and their current delinquency step;
    if that step has ``blocks_charges`` set (Restricted / Suspended by default),
    raise **402 Payment Required** before any external order is placed.  The
    check is scoped to the carrier being charged — an owner's delinquency locks
    only the carriers they fund, never the caller's other carriers.  When no
    owner / account / step applies, the charge is allowed (fail-open).
    """
    from fleetmule_core.services.billing import (  # noqa: PLC0415
        delinquency_service,
    )

    status_info = await delinquency_service.evaluate_carrier_status(db, client_id)
    if status_info["blocks_charges"]:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=(
                "Screenings are restricted because this account's balance is "
                f"past due ({status_info['step']}). Settle the balance to resume."
            ),
        )


def _parse_mc_number(raw: str | None) -> int | None:
    """Extract the integer MC number Datatruck requires from a stored string.

    Carrier MC numbers are stored as free-form strings (e.g. "MC-123456");
    Datatruck wants a bare integer. Returns ``None`` when no digits are present.
    """
    if not raw:
        return None
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    return int(digits) if digits else None


async def _get_active_datatruck_integration(
    db: AsyncSession, client_id: int
) -> CarrierIntegration | None:
    """Return the carrier's active Datatruck integration, if any."""
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.client_id == client_id,
            CarrierIntegration.provider == TelematicsProvider.datatruck,
            CarrierIntegration.status == IntegrationStatus.active,
        )
    )
    return result.one_or_none()


class ConsentType(StrEnum):
    fcra = "fcra"
    psp = "psp"
    clearinghouse = "clearinghouse"
    drug_alcohol = "drug_alcohol"
    mvr_release = "mvr_release"
    license_compliance = "license_compliance"
    other_compensated_work = "other_compensated_work"
    investigation_release = "investigation_release"
    drug_alcohol_policy_receipt = "drug_alcohol_policy_receipt"
    sms_consent = "sms_consent"
    all = "all"


class CollectionName(StrEnum):
    employment = "employment"
    address_history = "address-history"
    violations = "violations"
    accidents = "accidents"
    unemployment = "unemployment"
    driving_experience = "driving-experience"


COLLECTION_MAP = {
    CollectionName.employment: (
        EmploymentHistory,
        EmploymentHistoryCreate,
        "employment_history",
    ),
    CollectionName.address_history: (
        AddressHistory,
        AddressHistoryCreate,
        "address_history",
    ),
    CollectionName.violations: (Violation, ViolationCreate, "violations"),
    CollectionName.accidents: (Accident, AccidentCreate, "accidents"),
    CollectionName.unemployment: (
        UnemploymentPeriod,
        UnemploymentPeriodCreate,
        "unemployment_periods",
    ),
    CollectionName.driving_experience: (
        DrivingExperience,
        DrivingExperienceCreate,
        "driving_experience",
    ),
}


def format_remaining_time(seconds: int) -> str:
    """Format remaining seconds into readable format showing only the highest unit."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours > 0:
        return f"{hours} hour{'s' if hours > 1 else ''}"
    if minutes > 0:
        return f"{minutes} minute{'s' if minutes > 1 else ''}"
    return f"{secs} second{'s' if secs > 1 else ''}"


# What ``sort_by`` accepts on the list, and — through ``CandidateSortParams`` —
# what its description tells a caller it accepts.
_CANDIDATE_SORT_COLUMNS: dict[str, Any] = {
    "created_at": Driver.created_at,
    "first_name": Driver.first_name,
    "last_name": Driver.last_name,
    "status": Driver.status,
    "source": Driver.source,
    "archived_at": driver_archive.latest_archive_at(),
    "date_of_birth": Driver.date_of_birth,
    "date_of_hire": Driver.date_of_hire,
    "license_expiry": Driver.license_expiry,
    **(
        {"license_issue_date": LICENSE_ISSUE_DATE_COLUMN}
        if LICENSE_ISSUE_DATE_COLUMN is not None
        else {}
    ),
}
# The same four dates the list filters on, so one set of names answers both.
_CANDIDATE_DATE_SORTS = frozenset(
    {"date_of_birth", "date_of_hire", "license_expiry", "license_issue_date"}
)
CandidateSortParams = sort_params_for(_CANDIDATE_SORT_COLUMNS)


@router.get(
    "/",
    response_model=FleetPage[CandidateListItem],
    operation_id="list_candidates",
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    openapi_extra=agent_brief(
        "Lists hiring candidates (lead to onboarding), newest first, paged. Hired drivers: list_drivers. Who is stuck and why: list_candidate_readiness.",
        params={
            "archived_only": "True lists only archived candidates (every stage) instead of the live pipeline.",
            "driver_type": "Only candidates of this type: company, owner_operator, lease or lease_to_own.",
            "driving_mode": "Only solo or only team candidates. A candidate with neither recorded is left out of both.",
            "recruiter_user_id": "Only candidates assigned to this recruiter (a user id; the user must be a member of the carrier).",
            "size": "Rows per page, 1-100 (default 50). Ask for the next page with page.",
            "stage": "Only one pipeline stage: lead, screening, background_check, offer or onboarding. Ignored with archived_only.",
        },
    ),
)
async def list_candidates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: CandidateSortParams = Depends(),
    dates: PersonDateRangeParams = Depends(),
    stage: str | None = None,
    search: str | None = Query(
        None, max_length=200, description=PERSON_SEARCH_DESCRIPTION
    ),
    archived_only: bool = False,
    recruiter_user_id: int | None = None,
    driver_type: DriverType | None = None,
    driving_mode: DrivingMode | None = None,
    tag_filter: TagFilterParams = Depends(),
) -> Any:
    """List candidates for a client with pagination and sorting.

    By default only non-archived candidates in hiring statuses are returned.
    Pass ``archived_only=true`` to return only archived candidates (all stages).
    Pass ``recruiter_user_id`` to filter to candidates assigned to that recruiter.
    ``driving_mode`` matches only candidates with solo or team on file; one
    with none recorded is left out of either.
    """
    stmt = await hiring_service.list_for_client(
        db,
        client_id=client.id,
        stage=stage,
        search=search,
        archived_only=archived_only,
        recruiter_user_id=recruiter_user_id,
        driver_type=driver_type,
        driving_mode=driving_mode,
        **dates.service_kwargs(),
    )
    tag_clause = tag_filter.clause("driver")
    if tag_clause is not None:
        stmt = stmt.where(tag_clause)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns=_CANDIDATE_SORT_COLUMNS,
        default_column=Driver.created_at,
        nulls_last=_CANDIDATE_DATE_SORTS,
    )

    async def transform(items: list) -> list:
        rows = [d.model_dump() for d in items]
        await fill_archive_fields(db, rows)
        out = [CandidateListItem.model_validate(r) for r in rows]
        await attach_tags(db, client_id=client.id, target="driver", items=out)
        return out

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/",
    response_model=DriverRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="create_candidate",
    openapi_extra=agent_action(
        "create_candidate",
        brief="Creates a hiring candidate (stage lead). Check for a duplicate first. Sends nothing; follow with send_application. Hired drivers: create_driver.",
        params=person_params(creating=True),
        server_owned=person_server_owned(creating=True, record="candidate"),
    ),
)
# ``hiring_service.create_candidate`` takes the application-backed keys out of
# the payload before building the ``Driver`` row — see
# ``schemas.driver.APPLICATION_BACKED_FIELDS``.  Kept out of the docstring: that
# goes to the MCP tool description in full, and this is for the next maintainer.
async def create_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate_in: DriverCreate,
    client: ClientDep,
) -> Any:
    """Create a new candidate. Address (street_address, city, state_province,
    zip_postal) and endorsements are stored on the candidate's application
    record, so the response does not echo them; a 200 means they were
    saved. Send the address as those four separate parts, never as one line
    — an MVR or drug-screen order reads it from there and is refused naming
    whichever part is missing.
    """
    try:
        data = candidate_in.model_dump()
        await resolve_recruiter_assignment(db, client.id, data)
        return await hiring_service.create_candidate(
            db,
            actor=current_user,
            client_id=client.id,
            data=data,
        )
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_candidate_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create candidate",
        ) from exc


# ──────────────────────────────────────────────
# Universal application link management
# IMPORTANT: these static /application-link routes MUST appear before any
# /{candidate_id} dynamic routes to avoid path shadowing.
# ──────────────────────────────────────────────


async def _load_insurance_notifications(
    db: AsyncSession, driver_id: int
) -> list[InsuranceNotificationRead]:
    """Load the candidate's insurance notice history with captured replies.

    Newest send first, each carrying its insurance-agent replies (newest first)
    enriched with the follow-up task's status so the UI can offer an inline
    "Complete task" the same way the PEV tab does.
    """
    notif_result = await db.exec(
        select(InsuranceNotification)
        .where(InsuranceNotification.driver_id == driver_id)
        .order_by(InsuranceNotification.sent_at.desc())
    )
    notifications = list(notif_result.all())
    if not notifications:
        return []

    notif_ids = [n.id for n in notifications]
    resp_result = await db.exec(
        select(InsuranceResponse)
        .where(InsuranceResponse.insurance_notification_id.in_(notif_ids))
        .order_by(InsuranceResponse.received_at.desc())
    )
    responses = list(resp_result.all())

    # Bulk-fetch the linked follow-up tasks so reply blocks can show/complete
    # them without an N+1.
    task_ids = {r.task_id for r in responses if r.task_id}
    tasks_by_id: dict[int, Task] = {}
    if task_ids:
        task_result = await db.exec(select(Task).where(Task.id.in_(task_ids)))
        tasks_by_id = {t.id: t for t in task_result.all()}

    responses_by_notif: dict[int, list[InsuranceResponseRead]] = {}
    for response in responses:
        data = InsuranceResponseRead.model_validate(response, from_attributes=True)
        task = tasks_by_id.get(response.task_id) if response.task_id else None
        data.task_status = getattr(task.status, "value", None) if task else None
        responses_by_notif.setdefault(response.insurance_notification_id, []).append(
            data
        )

    result: list[InsuranceNotificationRead] = []
    for notification in notifications:
        data = InsuranceNotificationRead.model_validate(
            notification, from_attributes=True
        )
        data.responses = responses_by_notif.get(notification.id, [])
        result.append(data)
    return result


#: ``Carrier.settings`` key holding the carrier's own ``utm_source`` names.
#: Lives beside ``hiring_pipeline`` and ``application_questions`` rather than
#: in its own table — it is a short list of strings edited from one dialog.
APPLICATION_LINK_SOURCES_KEY = "application_link_sources"


def _carrier_apply_url(carrier: Carrier) -> str:
    """The carrier's apply link — always on the driver portal.

    The single place an apply URL is built, so the link a carrier copies from
    the dashboard and the one emailed or texted to a candidate are the same
    link. The carrier app hosts no application flow of its own.
    """
    base = get_settings().DRIVER_PORTAL_BASE_URL.rstrip("/")
    return f"{base}/apply/{carrier.public_application_token}"


def _build_application_link_read(carrier: Carrier) -> ApplicationLinkRead:
    """Build the ApplicationLinkRead response from a carrier.

    The link always opens the driver portal, where a candidate keeps one
    portable profile they can reuse for the next carrier instead of re-typing
    everything into a per-carrier form. The carrier app hosts no application
    flow of its own any more.

    Links already printed on a flyer or sent by SMS keep working: the carrier
    app's legacy ``/apply/start/<token>`` route forwards to the portal.
    """
    url = _carrier_apply_url(carrier)
    # ``settings`` is a free-form JSON column, so the saved value is only a
    # list because the writer here made it one. A dict or a bare string under
    # this key — written by an older shape, a fixture, or a hand-edited row —
    # would otherwise iterate into characters or keys, or 500 outright.
    saved_sources = (carrier.settings or {}).get(APPLICATION_LINK_SOURCES_KEY)
    if not isinstance(saved_sources, list):
        saved_sources = []
    return ApplicationLinkRead(
        enabled=carrier.public_application_enabled,
        token=carrier.public_application_token,
        url=url,
        custom_sources=[str(x) for x in saved_sources],
    )


@router.get(
    "/application-link",
    response_model=ApplicationLinkRead,
    dependencies=[Depends(require_carrier_permission("applications.manage_link"))],
    operation_id="get_application_link",
    openapi_extra=agent_brief(
        "Returns the carrier's shared apply link (url, on/off, token, tracking sources). Creates the token on first use. Sends nothing; send_application emails it.",
    ),
)
async def get_application_link(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the carrier's universal application link.

    Lazily generates a token on first access if one does not exist yet.
    """
    if client.public_application_token is None:
        client.public_application_token = secrets.token_urlsafe(32)
        await client.save(db)

    return _build_application_link_read(client)


@router.patch(
    "/application-link",
    response_model=ApplicationLinkRead,
    dependencies=[Depends(require_carrier_permission("applications.manage_link"))],
    operation_id="update_application_link",
    openapi_extra=agent_action(
        "update_settings",
        brief="Turns the carrier's shared apply link on or off, replaces its tracking sources, or regenerates it (old URL dies). Sends nothing. Confirm before regenerating.",
        params={
            "enabled": "True turns the shared apply link on; false turns it off, so candidates opening it see a closed page. Omit to leave as is.",
            "regenerate": "True issues a new link and permanently kills the old URL, including every flyer, text or email already sent. Confirm first; no undo.",
            "custom_sources": "REPLACES the saved list of tracking source names (utm_source values such as 'facebook', up to 20). Send the full list. Omit to leave as is.",
        },
    ),
)
async def update_application_link(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: ApplicationLinkUpdate,
) -> Any:
    """Update the carrier's universal application link settings.

    - ``enabled``: toggle the link on/off.
    - ``regenerate``: issue a new token, invalidating the old shared URL.
    """
    if body.enabled is not None:
        client.public_application_enabled = body.enabled

    if body.regenerate:
        client.public_application_token = secrets.token_urlsafe(32)

    if body.custom_sources is not None:
        # Rewrite the whole settings dict rather than mutating in place: the
        # column is plain JSON, so SQLAlchemy only notices a reassignment.
        settings_blob = dict(client.settings or {})
        settings_blob[APPLICATION_LINK_SOURCES_KEY] = body.custom_sources
        client.settings = settings_blob

    # Lazily generate a token if one doesn't exist yet
    if client.public_application_token is None:
        client.public_application_token = secrets.token_urlsafe(32)

    await client.save(db)
    return _build_application_link_read(client)


# An enum rather than a bare string so a value outside the set is refused with
# a 422. As a plain string a near-miss ("carriers", "fleetmule_team") matched
# nothing and returned an empty list — indistinguishable from "no one is
# blocked", which is the answer a model would then report. The docstring below
# is deliberately one line: it is copied into the generated tool schema as this
# parameter's description, so the reasoning above belongs in a comment where no
# model pays for it on every call.
class ReadinessOwnerFilter(StrEnum):
    """Who a readiness reason belongs to."""

    carrier = "carrier"
    driver = "driver"
    provider = "provider"
    fleetmule = "fleetmule"


@router.get(
    "/readiness",
    response_model=list[CandidateReadiness],
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="list_candidate_readiness",
    openapi_extra=agent_brief(
        "Scans the hiring pipeline for blocked candidates with owner and next action, by surname. Empty = none blocked. One person: get_candidate_readiness.",
    ),
)
async def list_candidate_readiness(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    owner: ReadinessOwnerFilter | None = Query(
        None,
        description="Only reasons owned by carrier, driver, provider or fleetmule.",
    ),
    include_ready: bool = Query(
        False, description="Include candidates with nothing outstanding."
    ),
    limit: int = Query(
        100,
        ge=1,
        le=500,
        description=(
            "How many candidates to examine, not how many to return: blocked "
            "ones are selected from this many, so a carrier with more than "
            "this can have blocked candidates the answer does not mention."
        ),
    ),
    offset: int = Query(
        0,
        ge=0,
        description=(
            "Where the scan starts, in the same surname order. Advance it by "
            "`limit` to examine the rest of a carrier larger than one scan."
        ),
    ),
) -> Any:
    """Every blocked candidate a scan of this carrier finds — never loop per
    candidate. Covers the hiring pipeline only, so an empty result means nobody
    *in the pipeline* is blocked, not nobody at all. `limit` bounds candidates
    examined, not returned, and the answer cannot say whether the scan reached
    the end — page with `offset` before reporting that nobody is blocked.

    Only this first paragraph becomes the generated manifest `summary`, capped
    at 400 characters, so the two things a model can get wrong from a correct
    response — reading an empty list as "nobody", and a truncated scan as the
    whole carrier — are stated inside it rather than below.

    Each reason carries an owner and a next action; answer from those verbatim
    and never invent one. Filter with `owner=carrier` for what the carrier can
    act on itself — the summary and next action then describe that party's work
    only. Blocked candidates only, unless `include_ready` is set. Archived
    candidates and already-hired drivers are out of scope: for one of those,
    call `get_candidate_readiness` with their id. The scan runs in surname
    order from `offset`, so paging it covers the carrier; `list_candidates`
    gives the count to page against.
    """
    # ``limit`` is applied to the scan, so the ordering decides which
    # candidates are examined at all. Without it that is whatever the database
    # returns, making "the first 100 of 240" an arbitrary slice that changes
    # between calls rather than an alphabetical prefix somebody can page
    # through. Sorted here rather than through apply_sorting because callers do
    # not choose this order: it exists to make truncation predictable.
    stmt = await hiring_service.list_for_client(db, client_id=client.id)
    stmt = stmt.order_by(Driver.last_name, Driver.first_name, Driver.id)
    rows = await db.exec(stmt.offset(offset).limit(limit))
    candidates = list(rows.all())

    if len(candidates) == limit:
        # The scan filled its window, so there may be candidates past it that
        # this answer does not mention — and the response is a bare list, so
        # nothing in it says so. Logged rather than swallowed: an agent
        # reporting "nobody is blocked" off a truncated scan is the one wrong
        # answer this endpoint exists to prevent, and this is what makes it
        # findable afterwards.
        logger.info(
            "candidate_readiness_scan_filled_window",
            client_id=client.id,
            limit=limit,
            offset=offset,
        )

    # Resolved once for the carrier, not once per candidate: these are two
    # queries for the whole page, against N+1 inside the loop below.
    context = await candidate_readiness_service.resolve_carrier_context(db, client.id)
    facts = await candidate_readiness_service.load_candidate_facts(
        db,
        client_id=client.id,
        driver_ids=[c.id for c in candidates if c.id is not None],
    )

    results = []
    for candidate in candidates:
        if candidate.id is None:
            continue
        # The owner filter goes through the engine rather than being applied to
        # the result here: is_blocked, next_action and summary are all derived
        # from the reason list, and narrowing it afterwards leaves those three
        # answering the unfiltered question.
        readiness = candidate_readiness_service.evaluate(
            candidate,
            facts.get(candidate.id, candidate_readiness_service.CandidateFacts()),
            context,
            owner=owner.value if owner else None,
        )
        if readiness.is_blocked or include_ready:
            results.append(readiness)

    return results


@router.get(
    "/{candidate_id}/readiness",
    response_model=CandidateReadiness,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_candidate_readiness",
    openapi_extra=agent_brief(
        "Explains why one candidate is stuck: reasons, each with an owner and next action. Works for any candidate. Whole carrier: list_candidate_readiness.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_candidate_readiness(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Why one candidate is stuck: reasons with an owner and a next action — never guess.

    Answer from these codes rather than reading pipeline columns and inferring.
    `waiting_on:<step>` means an earlier step has to finish first and names
    which one. A step reported `skipped` is one the carrier switched off, not
    one that was missed. For a whole carrier use the list route instead of
    calling this per candidate.
    """
    return await candidate_readiness_service.build_for_candidate(
        db, candidate=candidate
    )


@router.get(
    "/{candidate_id}/possible-duplicates",
    response_model=list[PossibleDuplicateRead],
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="list_candidate_possible_duplicates",
    openapi_extra=agent_brief(
        "Other live records here that look like the same person as this candidate. Usually empty. Read-only; merges nothing. Drivers: list_driver_possible_duplicates.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def list_candidate_possible_duplicates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Other live records at this carrier that look like the same person.

    Empty for almost every candidate.  A non-empty answer means this person's
    history is split across two rows — documents, PEV and the application are
    each keyed to one row id, so one of the two profiles will look partly
    empty.  Reading this merges nothing.
    """
    return await duplicate_read.list_possible_duplicates(db, candidate)


@router.get(
    "/{candidate_id}",
    response_model=CandidateDetailRead,
    operation_id="get_candidate",
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    openapi_extra=agent_brief(
        "Returns one candidate's profile: stage, hiring-step statuses, activity log, insurance notices, carrier-question answers. Form answers: get_candidate_application",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Get candidate detail."""
    activities = await hiring_service.get_candidate_activities(db, candidate.id)
    detail = CandidateDetailRead.model_validate(candidate)
    await fill_archive_fields_on(db, detail)
    detail.activities = activities
    detail.insurance_notifications = await _load_insurance_notifications(
        db, candidate.id
    )
    detail.question_answers = await attribution_read.load_question_answers(
        db, candidate
    )
    detail.referral = await attribution_read.build_referral_read(db, candidate)
    detail.ssn_on_file = await driver_service.ssn_on_file(db, candidate.id)
    await attach_tags(
        db, client_id=candidate.client_id, target="driver", items=[detail]
    )
    return detail


@router.patch(
    "/{candidate_id}",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="update_candidate",
    openapi_extra=agent_action(
        "update_driver",
        brief="Edits a candidate's profile (name, contact, CDL, address, recruiter). Sends nothing. Hiring steps, archive and termination have their own tools.",
        params=person_params(
            creating=False,
            candidate_id="Id of the candidate (a hiring-stage person); find it with list_candidates.",
        ),
        server_owned=person_server_owned(creating=False, record="candidate"),
    ),
)
async def update_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate_in: DriverUpdate,
    candidate: CandidateDep,
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Update a candidate. Address (street_address, city, state_province,
    zip_postal) and endorsements are stored on the candidate's application
    record, so the response does not echo them; a 200 means they were
    saved. Send the address as those four separate parts, never as one line
    — an MVR or drug-screen order reads it from there and is refused naming
    whichever part is missing.

    An explicit null on any of those five clears the stored value, if one is
    stored; omitting the key leaves it alone.

    ``ssn`` goes on the application too, write-only: a blank or null keeps the
    one on file.
    """
    from src.services.unifiedchat_service.driver_contact_sync import (
        driver_contact_fields_changed,
        sync_driver_to_contact,
    )

    data = candidate_in.model_dump(exclude_unset=True)
    refuse_integration_fields(data)
    await resolve_recruiter_assignment(db, candidate.client_id, data)
    try:
        result = await hiring_service.update_candidate(
            db,
            actor=current_user,
            client_id=candidate.client_id,
            candidate=candidate,
            data=data,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None

    if driver_contact_fields_changed(data.keys()):
        try:
            await sync_driver_to_contact(db, driver=result, dispatcher=dispatcher)
        except Exception:
            logger.warning(
                "candidate_contact_sync_failed",
                candidate_id=candidate.id,
                client_id=candidate.client_id,
                exc_info=True,
            )

    return result


@router.delete(
    "/{candidate_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="archive_candidate",
    openapi_extra=agent_action(
        "update_driver",
        brief="Archives a candidate (hidden from hiring lists, history kept); restore_candidate undoes it. Not for a hired driver (archive_driver) or a rejection.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def archive_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> None:
    """Archive: status ``archived``, recorded as an activity."""
    try:
        await hiring_service.archive_candidate(
            db, actor=current_user, client_id=candidate.client_id, candidate=candidate
        )
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "archive_candidate_failed",
            client_id=candidate.client_id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete candidate",
        ) from exc


@router.post(
    "/{candidate_id}/restore",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="restore_candidate",
    openapi_extra=agent_action(
        "update_driver",
        brief="Restores an archived candidate to the hiring stage it was archived from. Not for archived drivers (restore_driver) or vehicles (restore_vehicle).",
        params={
            "candidate_id": "Id of the ARCHIVED candidate; find it with list_candidates (archived_only=true)."
        },
    ),
)
async def restore_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Restore an archived candidate to the stage it was archived from."""
    try:
        return await hiring_service.restore_candidate(
            db, actor=current_user, client_id=client.id, candidate=candidate
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None


@router.post(
    "/{candidate_id}/transfer",
    response_model=DriverRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="transfer_candidate",
    openapi_extra=agent_action(
        "other",
        brief="Copies a candidate, application and documents to another carrier as a new lead and archives the original here. Sends nothing. Confirm first.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "target_carrier_id": "Id of the carrier to copy the candidate into; find it with list_carriers. The user needs hiring access to that carrier.",
        },
    ),
)
async def transfer_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: CandidateTransferRequest,
) -> Any:
    """Copy a candidate to another carrier and archive it here.

    The destination carrier gets a fresh lead-stage candidate with the
    profile, application data and documents copied across. Nothing is sent —
    the destination sends its own application and consent links afterwards.
    """
    try:
        target = await client_service.resolve_for_user(
            db, current_user, hint=body.target_carrier_id
        )
    except DomainNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Carrier with id={body.target_carrier_id} does not exist",
        ) from None
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to the destination carrier",
        ) from None

    if not await has_carrier_permission(db, current_user, target.id, "hiring.manage"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"You need hiring permission on '{target.name}' "
                "to transfer candidates into it"
            ),
        )

    try:
        created = await hiring_service.transfer_candidate(
            db,
            actor=current_user,
            source_client_id=client.id,
            target_client_id=target.id,
            candidate=candidate,
            source_name=client.name,
            target_name=target.name,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None

    # The service only flushes, so the transfer is not durable until this
    # commit — do not return before it.
    await db.commit()
    return created


@router.post(
    "/{candidate_id}/advance",
    response_model=AdvanceResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="advance_stage",
    openapi_extra=agent_action(
        "advance_stage",
        brief="Moves a candidate to a pipeline stage, no step checks; active = hired (documents move to the driver). Notifies staff, not the candidate. Not terminate/archive",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "stage": "Target stage: lead, screening, background_check, offer, onboarding, active (hired) or inactive. Terminated and archived have their own tools.",
            "notes": "Optional reason saved on the stage-change entry in the activity log.",
            "create_in_datatruck": "True also creates the driver in Datatruck when stage is active and the carrier has Datatruck connected (needs the carrier's MC number). Default false.",
        },
    ),
)
async def advance_stage(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    stage_in: StageUpdate,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Advance candidate to next stage (with gating checks).

    When ``stage_in.create_in_datatruck`` is set and the candidate is being
    hired (stage=active) for a carrier with an active Datatruck integration,
    the driver is also created in Datatruck. A missing carrier MC number blocks
    the hire (Datatruck requires it); any other Datatruck failure is
    non-blocking — the hire still completes and the failure is reported back.
    """
    # --- DataTruck pre-checks (before any writes, so a hard error blocks the
    #     hire entirely) ---
    datatruck_integration: CarrierIntegration | None = None
    mc_number: int | None = None
    if stage_in.create_in_datatruck and stage_in.stage == DriverStatus.active:
        datatruck_integration = await _get_active_datatruck_integration(db, client.id)
        if datatruck_integration is not None:
            mc_number = _parse_mc_number(client.mc_number)
            if mc_number is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Carrier MC number is required to create a driver in "
                        "DataTruck. Set the carrier's MC number first."
                    ),
                )

    old_stage = candidate.status
    try:
        result = await hiring_service.advance_stage(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            new_stage=stage_in.stage,
            notes=stage_in.notes,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    # --- Notification: Candidate Stage Changed ---
    try:
        from fleetmule_core.services.notification_service import (
            notify_candidate_stage_changed,
        )

        await notify_candidate_stage_changed(
            client_id=client.id,
            candidate_id=candidate.id,
            candidate_name=f"{candidate.first_name} {candidate.last_name or ''}".strip(),
            old_stage=old_stage.value.replace("_", " ").title()
            if old_stage
            else "Unknown",
            new_stage=stage_in.stage.value.replace("_", " ").title(),
            db=db,
        )
    except Exception:
        logger.exception(
            "stage_changed_notification_failed",
            candidate_id=candidate.id,
        )

    # Commit the hire first so it is durable regardless of the Datatruck push.
    await db.commit()

    # --- Best-effort Datatruck driver creation ---
    datatruck_result: DatatruckHireResult | None = None
    if datatruck_integration is not None and mc_number is not None:
        push = await datatruck_sync_service.push_driver_to_datatruck(
            db,
            integration=datatruck_integration,
            driver=candidate,
            mc_number=mc_number,
            datatruck_svc=get_datatruck_service(),
            encryption_svc=get_encryption_service(),
        )
        datatruck_result = DatatruckHireResult(**push)

    return AdvanceResult(driver=result, datatruck=datatruck_result)


@router.post(
    "/{candidate_id}/send-application",
    response_model=SendApplicationResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="send_application",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Emails the candidate the carrier's application link (needs an email on file); they fill it in. Not consents (send_consents). withdraw_application cancels it.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {send_email: bool} - email the link (default true). Omit to send the email.",
        },
        server_owned={
            "send_sms": "Texting needs the candidate's recorded SMS consent, which an agent cannot confirm. Email the link, or ask a person to send the text."
        },
    ),
)
async def send_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: SendApplicationRequest | None = None,
) -> Any:
    """Send application link to candidate via email and/or SMS.

    The candidate is invited through the carrier's universal apply link on the
    driver portal, not a per-candidate tokenized link into this app. When they
    identify themselves there the portal adopts the record this carrier
    already has for them rather than creating a second one.
    """
    send_email = body.send_email if body else True
    send_sms = body.send_sms if body else False

    # The invite now rides the carrier's public link, so it has to be on — an
    # invite sent while it is off would land the candidate on the portal's
    # "not accepting applications" page. Fail loudly here instead, since the
    # carrier can fix it from the same screen.
    if not client.public_application_enabled:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "This carrier's application link is turned off, so an invited "
                "candidate could not open it. Turn the application link on to "
                "send applications."
            ),
        )
    # Lazily minted on first use, exactly as GET /application-link does — a
    # carrier that has never opened that screen still has no token.
    if client.public_application_token is None:
        client.public_application_token = secrets.token_urlsafe(32)
        await client.save(db)

    apply_url = _carrier_apply_url(client)

    try:
        result = await hiring_service.send_application_link(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            client_name=client.name,
            apply_url=apply_url,
            send_email=send_email,
            send_sms=send_sms,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except SmsInvalidNumberError as exc:
        # Core sends the text itself and raises this before it writes
        # anything, so a refused number is not counted as a send.
        raise _invalid_sms_number(candidate, exc) from exc

    # A core that predates that reports "sms_pending" and leaves the text to
    # this layer; without this it would be counted and never sent.
    if send_sms and "sms_pending" in result.get("channels", []):
        application_link = apply_url
        sms_service = get_sms_service()
        if sms_service.is_configured():
            try:
                await sms_service.send_hiring_sms(
                    candidate,
                    "application_link",
                    {
                        "candidateName": f"{candidate.first_name} {candidate.last_name}",
                        "clientName": client.name,
                        "applicationLink": application_link,
                    },
                )
            except SmsInvalidNumberError as exc:
                raise _invalid_sms_number(candidate, exc) from exc

    warnings = result.get("warnings", [])
    return SendApplicationResponse(candidate=candidate, warnings=warnings)


@router.post(
    "/{candidate_id}/send-consents",
    response_model=SendConsentsResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="send_consents",
    openapi_extra=agent_action(
        "send_agreement",
        brief="Emails the candidate the consent forms to sign (needs an email on file); they sign, you cannot. Not the application. withdraw_consents cancels it.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {send_email: bool} - email the link (default true). Omit to send the email.",
        },
        server_owned={
            "send_sms": "Texting needs the candidate's recorded SMS consent, which an agent cannot confirm. Email the link, or ask a person to send the text."
        },
    ),
)
async def send_consents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: SendConsentsRequest | None = None,
) -> Any:
    """Send consent request to candidate via email and/or SMS."""
    send_email = body.send_email if body else True
    send_sms = body.send_sms if body else False

    try:
        result = await hiring_service.send_consent_link(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            client_name=client.name,
            frontend_base_url=get_settings().FRONTEND_BASE_URL,
            send_email=send_email,
            send_sms=send_sms,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except SmsInvalidNumberError as exc:
        raise _invalid_sms_number(candidate, exc) from exc

    # For a core that still reports "sms_pending" (see send-application).
    if send_sms and "sms_pending" in result.get("channels", []):
        consent_url = result.get("consent_url", "")
        sms_service = get_sms_service()
        if sms_service.is_configured():
            try:
                await sms_service.send_hiring_sms(
                    candidate,
                    "consent_link",
                    {
                        "candidateName": f"{candidate.first_name} {candidate.last_name}",
                        "clientName": client.name,
                        "applicationLink": consent_url,
                    },
                )
            except SmsInvalidNumberError as exc:
                raise _invalid_sms_number(candidate, exc) from exc

    warnings = result.get("warnings", [])
    return SendConsentsResponse(candidate=candidate, warnings=warnings)


@router.post(
    "/{candidate_id}/withdraw-application",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="withdraw_application",
    openapi_extra=agent_action(
        "update_driver",
        brief="Cancels the candidate's application link and marks it withdrawn. Refused once submitted. Does not notify the candidate. Consents: withdraw_consents.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {reason: text up to 500 chars}, saved in the activity log. Omit for no reason.",
        },
    ),
)
async def withdraw_application(
    db: AsyncSessionDep,
    client: ClientDep,
    user: CurrentUser,
    candidate: CandidateDep,
    body: WithdrawRequest | None = None,
) -> Any:
    """Withdraw/cancel the application link for a candidate."""
    reason = body.reason if body else None

    try:
        await hiring_service.withdraw_application_link(
            db,
            actor=user,
            candidate=candidate,
            reason=reason,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    await db.commit()
    return {"status": "withdrawn"}


@router.post(
    "/{candidate_id}/withdraw-consents",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="withdraw_consents",
    openapi_extra=agent_action(
        "update_driver",
        brief="Cancels the candidate's consent-forms link and marks it withdrawn. Refused once consents are submitted. Does not notify them. Application: withdraw_application.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {reason: text up to 500 chars}, saved in the activity log. Omit for no reason.",
        },
    ),
)
async def withdraw_consents(
    db: AsyncSessionDep,
    client: ClientDep,
    user: CurrentUser,
    candidate: CandidateDep,
    body: WithdrawRequest | None = None,
) -> Any:
    """Withdraw/cancel the consent link for a candidate."""
    reason = body.reason if body else None

    try:
        await hiring_service.withdraw_consent_link(
            db,
            actor=user,
            candidate=candidate,
            reason=reason,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    await db.commit()
    return {"status": "withdrawn"}


@router.post(
    "/{candidate_id}/reject-application",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="reject_application",
    openapi_extra=agent_action(
        "advance_stage",
        brief="Marks a SUBMITTED application rejected, with an optional reason. Does not change the stage, archive or notify the candidate. Refused if not submitted.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {reason: text up to 500 chars} for the rejection, saved on the candidate. Omit for no reason.",
        },
    ),
)
async def reject_application(
    db: AsyncSessionDep,
    client: ClientDep,
    user: CurrentUser,
    candidate: CandidateDep,
    body: RejectApplicationRequest | None = None,
) -> Any:
    """Reject a submitted application."""
    reason = body.reason if body else None

    try:
        await hiring_service.reject_application(
            db,
            actor=user,
            candidate=candidate,
            reason=reason,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    await db.commit()
    return {"status": "rejected"}


@router.get(
    "/{candidate_id}/application",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_candidate_application",
    openapi_extra=agent_brief(
        "Returns the candidate's full application: personal data, job, address, violation and accident history, SSN last four only. Edit: update_candidate_application.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_candidate_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Get full driver application data for a candidate."""

    app = await candidate.get_application(db)

    await db.refresh(app, ["driving_experience"])
    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["ssn_last_four"] = _ssn_last_four(app.ssn_decrypted)
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]
    res["portal_progress"] = _portal_progress(candidate)

    return res


async def _standalone_pev_employer_names(
    db: AsyncSession, *, driver_id: int, client_id: int
) -> list[str]:
    """Employer names from PEV requests not linked to employment history."""
    result = await db.exec(
        select(PevRequest).where(
            PevRequest.driver_id == driver_id,
            PevRequest.client_id == client_id,
            PevRequest.employment_history_id.is_(None),  # type: ignore[union-attr]
        )
    )
    names: list[str] = []
    for pev in result.all():
        if pev.employer_name:
            names.append(pev.employer_name)
    return names


@router.get(
    "/{candidate_id}/psp-pev-comparison",
    response_model=PspPevComparisonStatusRead,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_psp_pev_comparison",
    openapi_extra=agent_brief(
        "Compares carriers in the candidate's PSP report (last 3 years) with employment history and PEV requests to spot unverified employers. Fix: add_psp_pev_employer.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_psp_pev_comparison(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Compare PSP inspection carriers (last 3 years) to PEV employment history."""
    from fleetmule_core.services.psp_employment_service import (
        build_psp_pev_comparison_status,
    )

    app = await candidate.get_application(db)
    await db.refresh(app, ["employment_history"])
    standalone_names = await _standalone_pev_employer_names(
        db,
        driver_id=candidate.id,
        client_id=client.id,  # type: ignore[arg-type]
    )
    return build_psp_pev_comparison_status(
        candidate.psp_raw_response,
        list(app.employment_history),
        standalone_names,
    )


@router.post(
    "/{candidate_id}/psp-pev-comparison/add-employer",
    response_model=PspPevAddEmployerResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="add_psp_pev_employer",
    openapi_extra=agent_action(
        "update_driver",
        brief="Adds a carrier found in the PSP report to the application's employment history and creates its PEV request. Emails nobody (send_pev_request does).",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "dot": "USDOT number of the employer carrier as shown by get_psp_pev_comparison (digits).",
            "carrier_name": "Name of the employer carrier as shown by get_psp_pev_comparison.",
        },
    ),
)
async def add_psp_pev_employer(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    body: PspPevAddEmployerRequest,
) -> Any:
    """Add a missing PSP carrier to employment history and create a PEV request."""
    from fleetmule_core.services.pev_service import pev_service
    from fleetmule_core.services.psp_employment_service import (
        PspEmployerRef,
        add_psp_employer_to_application,
        normalize_dot,
    )

    ref = PspEmployerRef(
        dot=normalize_dot(body.dot),
        carrier_name=body.carrier_name.strip(),
    )
    if not ref.dot:
        raise HTTPException(status_code=422, detail="A valid DOT number is required")

    entry, error = await add_psp_employer_to_application(db, driver=candidate, ref=ref)
    if error:
        raise HTTPException(status_code=409, detail=error)
    assert entry is not None

    try:
        await pev_service.create_pev_request_for_entry(
            db=db,
            entry=entry,
            driver_id=candidate.id,  # type: ignore[arg-type]
            client_id=candidate.client_id,
        )
    except Exception:
        logger.exception(
            "psp_pev_add_pev_auto_create_failed",
            entry_id=entry.id,
            driver_id=candidate.id,
        )

    app = await candidate.get_application(db)
    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)
    await _persist_progress(candidate, app, db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_added",
        description=(
            f"PSP employer {ref.carrier_name} (DOT {ref.dot}) added to "
            f"employment by {user_display_name(current_user)}"
        ),
        metadata_={
            "collection": "employment",
            "entry_id": entry.id,
            "source": "psp_pev_comparison",
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    await db.commit()
    await db.refresh(entry)

    return PspPevAddEmployerResponse(
        employment_entry=EmploymentHistoryRead.model_validate(
            entry, from_attributes=True
        ),
    )


def _has_digits(value: object) -> bool:
    """True when *value* is a string holding at least one digit."""
    return isinstance(value, str) and any(ch.isdigit() for ch in value)


def _ssn_last_four(raw: str | None) -> str | None:
    """Return only the last 4 digits of an SSN string, or None."""
    if not raw:
        return None
    digits = "".join(c for c in raw if c.isdigit())
    return digits[-4:] if len(digits) >= 4 else None


def _portal_progress(candidate) -> dict | None:
    """The driver portal's progress snapshot, in this API's field names.

    Which application questions a portal applicant has answered so far —
    booleans, never the answers (core ``driver_application_progress_service``).
    Core reports the SSN as ``ssn``; this API only ever exposes its last four,
    so the flag goes under that name, beside the field it describes.
    """
    progress = candidate.portal_progress
    if not progress:
        return None
    fields = dict(progress.get("fields") or {})
    if "ssn" in fields:
        fields["ssn_last_four"] = fields.pop("ssn")
    return {**progress, "fields": fields}


def _build_application_response(app, candidate) -> dict:
    """Build the standard application response dict."""
    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["ssn_last_four"] = _ssn_last_four(app.ssn_decrypted)
    for _, _, rel_attr in COLLECTION_MAP.values():
        res[rel_attr] = [x.model_dump() for x in getattr(app, rel_attr)]
    res["portal_progress"] = _portal_progress(candidate)
    return res


@router.patch(
    "/{candidate_id}/application",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="update_candidate_application",
    openapi_extra=agent_action(
        "update_driver",
        brief="Edits the candidate's application answers as a manager (marks it manager-modified). Consents and signatures can't be set. Sends nothing.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
        server_owned=application_server_owned(),
    ),
)
async def update_candidate_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    body: DriverApplicationUpdate,
) -> Any:
    """Update driver application fields (manager edit)."""
    app = await candidate.get_application(db)

    PROTECTED_FIELDS = PROTECTED_APPLICATION_FIELDS

    data = body.model_dump(exclude_unset=True)
    data = {k: v for k, v in data.items() if k not in PROTECTED_FIELDS}
    # A blank, null, whitespace-only or digit-free SSN keeps the one on file
    # (the setter would erase it). Dropped before the diff and apply loops.
    if "ssn" in data and not _has_digits(data["ssn"]):
        del data["ssn"]

    if not data:
        await db.refresh(app, ["driving_experience"])
        return _build_application_response(app, candidate)

    # Build change diff for audit
    changes = {}
    for field, value in data.items():
        if field == "ssn":
            old_value = app.ssn_decrypted
            changes["ssn"] = {
                "old": "[provided]" if old_value else None,
                "new": "[provided]" if value else None,
            }
            continue  # skip the normal comparison below
        old_value = getattr(app, field, None)
        if old_value != value:
            changes[field] = {
                "old": str(old_value) if old_value is not None else None,
                "new": str(value) if value is not None else None,
            }

    # Apply changes
    for field, value in data.items():
        if field == "ssn":
            app.ssn_decrypted = value
        else:
            setattr(app, field, value)

    # Set manager modified flag
    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    await _persist_progress(candidate, app, db)

    # Log activity
    if changes:
        activity = CandidateActivity(
            driver_id=candidate.id,
            type="application_edited",
            description=f"Application edited by {user_display_name(current_user)} ({len(changes)} field(s) changed)",
            metadata_={"changes": changes},
            actor_id=str(current_user.id),
        )
        await activity.save(db)

    await db.refresh(app, ["driving_experience"])
    return _build_application_response(app, candidate)


@internal_router.post(
    "/{candidate_id}/application/{collection}",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="add_candidate_application_entry",
    openapi_extra=agent_action(
        "update_driver",
        brief="Adds one entry (job, address, violation, accident, gap, driving experience) to the application. A job WITH employer email also emails them a PEV request.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "collection": "Which list to add to: employment, address-history, violations, accidents, unemployment or driving-experience.",
            "body": "The entry's fields as an object, by collection. employment: employer_name, start_date, end_date, employer_address, employer_city, employer_state, employer_zip, employer_country, employer_phone, employer_email (emails them a PEV request), employer_dot. address-history: street_address, city, state_province, zip_postal, country, from_date, to_date. violations: violation_date, violation_type, location, state_province, in_commercial_vehicle, penalty, fine_amount. accidents: accident_date, location, city, state_province, description, fatalities, injuries, hazmat_spill, preventable, vehicle_towed, in_commercial_vehicle, dot_recordable, ticketed. unemployment: from_date, to_date, reason. driving-experience: equipment_type, date_from, date_to, approx_miles. Dates are ISO (YYYY-MM-DD).",
        },
    ),
)
async def add_application_entry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    collection: CollectionName,
    body: dict[str, Any] = Body(...),
) -> Any:
    """Add a collection entry to the application."""
    model_cls, schema_cls, rel_attr = COLLECTION_MAP[collection]

    try:
        validated = schema_cls.model_validate(body)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e

    app = await candidate.get_application(db)
    entry = model_cls(
        driver_application_id=app.id, **validated.model_dump(exclude_unset=True)
    )
    await entry.save(db)
    await db.refresh(app, [rel_attr])

    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    await _persist_progress(candidate, app, db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_added",
        description=f"{collection.value} entry added by {user_display_name(current_user)}",
        metadata_={"collection": collection.value, "entry_id": entry.id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # Auto-create PEV request for new employment entries
    if collection == CollectionName.employment:
        from fleetmule_core.services.pev_service import pev_service

        try:
            await pev_service.create_pev_request_for_entry(
                db=db,
                entry=entry,
                driver_id=candidate.id,
                client_id=candidate.client_id,
            )
        except Exception:
            logger.exception(
                "pev_auto_create_failed",
                entry_id=entry.id,
                driver_id=candidate.id,
            )

    try:
        await db.refresh(app, ["driving_experience"])
        return _build_application_response(app, candidate)
    except Exception:
        # PEV sub-operations may have left the DB transaction in a failed
        # state (InFailedSQLTransactionError).  Roll back the broken
        # transaction, re-fetch the application with all relationships
        # (selectin-loaded), and return a clean response.
        # NOTE: rollback() expires ALL ORM attributes (including PKs);
        # db.refresh() uses the identity-key (not __dict__) internally,
        # so it can re-hydrate the expired candidate object.
        logger.warning(
            "add_application_entry_refresh_failed_rolling_back",
            driver_id=candidate.id,
            exc_info=True,
        )
        await db.rollback()
        await db.refresh(candidate)
        app = await candidate.get_application(db)
        return _build_application_response(app, candidate)


@internal_router.put(
    "/{candidate_id}/application/{collection}/{entry_id}",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="update_candidate_application_entry",
    openapi_extra=agent_action(
        "update_driver",
        brief="Edits one application history entry (job, address, violation...), changing only the fields sent. Sends nothing. Remove: delete_candidate_application_entry.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "collection": "Which list the entry is in: employment, address-history, violations, accidents, unemployment or driving-experience.",
            "entry_id": "Id of the entry to change; read it from get_candidate_application (its id inside that list).",
            "body": "Only the fields to change, same names as add_candidate_application_entry for that collection. Dates are ISO (YYYY-MM-DD). Fields left out keep their value.",
        },
    ),
)
async def update_application_entry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    collection: CollectionName,
    entry_id: int,
    body: dict[str, Any] = Body(...),
) -> Any:
    """Update a collection entry in the application."""
    model_cls, schema_cls, rel_attr = COLLECTION_MAP[collection]

    app = await candidate.get_application(db)

    result = await db.exec(
        select(model_cls).where(
            model_cls.id == entry_id,
            model_cls.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    try:
        validated = schema_cls.model_validate(body)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e
    entry_data = validated.model_dump(exclude_unset=True)
    for field, value in entry_data.items():
        setattr(entry, field, value)
    await entry.save(db)
    await db.refresh(app, [rel_attr])

    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    await _persist_progress(candidate, app, db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_updated",
        description=f"{collection.value} entry updated by {user_display_name(current_user)}",
        metadata_={"collection": collection.value, "entry_id": entry_id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    try:
        await db.refresh(app, ["driving_experience"])
        return _build_application_response(app, candidate)
    except Exception:
        # PEV sub-operations may have left the DB transaction in a failed
        # state (InFailedSQLTransactionError).  Roll back the broken
        # transaction, re-fetch the application with all relationships
        # (selectin-loaded), and return a clean response.
        logger.warning(
            "update_application_entry_refresh_failed_rolling_back",
            driver_id=candidate.id,
            entry_id=entry_id,
            exc_info=True,
        )
        await db.rollback()
        await db.refresh(candidate)
        app = await candidate.get_application(db)
        return _build_application_response(app, candidate)


@internal_router.delete(
    "/{candidate_id}/application/{collection}/{entry_id}",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="delete_candidate_application_entry",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes one entry (a job, address, violation, accident...) from the candidate's application. No undo.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "collection": "Which list the entry is in, e.g. employment, address-history, violations, accidents.",
            "entry_id": "Id of the entry; get_candidate_application lists them.",
        },
    ),
)
async def delete_application_entry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    collection: CollectionName,
    entry_id: int,
) -> Any:
    """Delete a collection entry from the application."""
    model_cls, _, rel_attr = COLLECTION_MAP[collection]

    app = await candidate.get_application(db)

    result = await db.exec(
        select(model_cls).where(
            model_cls.id == entry_id,
            model_cls.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    # Delete the linked pending PevRequest before removing the employment entry
    _pev_txn_broken = False
    if collection == CollectionName.employment:
        from fleetmule_core.services.pev_service import pev_service

        try:
            await pev_service.handle_employment_entry_deletion(
                db=db,
                employment_history_id=entry.id,
            )
        except Exception:
            # Log BEFORE rollback — rollback() expires all ORM attributes
            # (including PKs), making them inaccessible in async context.
            logger.exception(
                "pev_delete_on_entry_removal_failed",
                entry_id=entry_id,
                driver_id=candidate.id,
            )
            await db.rollback()
            _pev_txn_broken = True

    if _pev_txn_broken:
        # Rollback expired all ORM objects.  db.refresh() uses the
        # identity-key (not __dict__) internally to re-hydrate them.
        await db.refresh(candidate)
        app = await candidate.get_application(db)
        result = await db.exec(
            select(model_cls).where(
                model_cls.id == entry_id,
                model_cls.driver_application_id == app.id,
            )
        )
        entry = result.one_or_none()
        if not entry:
            raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.flush()
    await db.refresh(app, [rel_attr])

    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    await _persist_progress(candidate, app, db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_deleted",
        description=f"{collection.value} entry deleted by {user_display_name(current_user)}",
        metadata_={"collection": collection.value, "entry_id": entry_id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    try:
        await db.refresh(app, ["driving_experience"])
        return _build_application_response(app, candidate)
    except Exception:
        logger.warning(
            "delete_application_entry_refresh_failed_rolling_back",
            driver_id=candidate.id,
            entry_id=entry_id,
            exc_info=True,
        )
        await db.rollback()
        await db.refresh(candidate)
        app = await candidate.get_application(db)
        return _build_application_response(app, candidate)


@export_router.get(
    "/{candidate_id}/export-pdf",
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="export_candidate_application_pdf",
)
async def export_candidate_application_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Response:
    """Generate and return a PDF of the candidate's application."""
    from fleetmule_core.services.docs.pdf import pdf_service

    app = await candidate.get_application(db)
    await db.refresh(app, ["driving_experience"])

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["client_name"] = app.driver.client.name
    if app.driver.client:
        res["client_address"] = build_client_full_address(app.driver.client)
        res["client_phone"] = app.driver.client.phone
        res["client_email"] = None
    res["ssn_decrypted"] = app.ssn_decrypted
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]

    driver_name = f"{candidate.first_name} {candidate.last_name}"
    pdf_bytes = pdf_service.generate_application_pdf(
        app_data=res, driver_name=driver_name
    )

    from src.utils.filename import sanitize_filename

    raw_filename = f"Application_{candidate.first_name}_{candidate.last_name}__at_{candidate.client.name}.pdf".replace(
        " ", "_"
    )
    filename = sanitize_filename(raw_filename)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@export_router.get(
    "/{candidate_id}/consents/export-pdf",
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="export_candidate_consent_pdf",
)
async def export_candidate_consent_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    client: ClientDep,
    consent_type: ConsentType = Query(..., description="Consent form type to export"),
) -> StreamingResponse:
    """Generate and return a PDF of the candidate's signed consent form(s)."""
    from io import BytesIO

    from fleetmule_core.services.docs.pdf import pdf_service

    app = await candidate.get_application(db)

    # Map consent_type to the boolean field that must be True
    consent_field_map = {
        ConsentType.fcra: "fcra_consent",
        ConsentType.psp: "psp_consent",
        ConsentType.clearinghouse: "clearinghouse_consent",
        ConsentType.drug_alcohol: "drug_alcohol_consent",
        ConsentType.mvr_release: "mvr_release_consent",
        ConsentType.license_compliance: "license_compliance_consent",
        ConsentType.other_compensated_work: "other_compensated_work_consent",
        ConsentType.investigation_release: "investigation_release_consent",
        ConsentType.drug_alcohol_policy_receipt: "drug_alcohol_policy_receipt",
        ConsentType.sms_consent: "sms_consent",
    }

    if consent_type != ConsentType.all:
        field = consent_field_map[consent_type]
        if not getattr(app, field):
            raise HTTPException(
                status_code=400,
                detail=f"Consent '{consent_type.value}' has not been signed yet.",
            )
    else:
        # For "all", require at least one consent to be signed
        any_signed = any(getattr(app, f) for f in consent_field_map.values())
        if not any_signed:
            raise HTTPException(
                status_code=400,
                detail="No consents have been signed yet.",
            )

    driver_name = f"{candidate.first_name} {candidate.last_name}"
    signature_name = app.signature_name or driver_name
    signature_data = app.signature_data
    signed_date = (
        app.submitted_at.strftime("%Y-%m-%d")
        if app.submitted_at
        else datetime.now(UTC).strftime("%Y-%m-%d")
    )
    ssn = app.ssn_decrypted
    license_number = candidate.license_number
    license_state = candidate.license_state
    license_expiration = str(app.license_expiration) if app.license_expiration else None
    company_name = client.name

    if consent_type == ConsentType.fcra:
        pdf_bytes = pdf_service.generate_fcra_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
        )
        label = "fcra_consent"
    elif consent_type == ConsentType.psp:
        pdf_bytes = pdf_service.generate_psp_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            company_name=company_name,
        )
        label = "psp_consent"
    elif consent_type == ConsentType.clearinghouse:
        pdf_bytes = pdf_service.generate_clearinghouse_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            license_number=license_number,
            license_state=license_state,
        )
        label = "clearinghouse_consent"
    elif consent_type == ConsentType.drug_alcohol:
        pdf_bytes = pdf_service.generate_drug_alcohol_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
        )
        label = "drug_alcohol_consent"
    elif consent_type == ConsentType.mvr_release:
        pdf_bytes = pdf_service.generate_mvr_release_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            company_name=company_name,
            license_number=license_number,
            license_state=license_state,
        )
        label = "mvr_release_consent"
    elif consent_type == ConsentType.license_compliance:
        pdf_bytes = pdf_service.generate_license_compliance_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            license_number=license_number,
            license_state=license_state,
            license_expiration=license_expiration,
        )
        label = "license_compliance_consent"
    elif consent_type == ConsentType.other_compensated_work:
        pdf_bytes = pdf_service.generate_other_compensated_work_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "other_compensated_work_consent"
    elif consent_type == ConsentType.investigation_release:
        pdf_bytes = pdf_service.generate_investigation_release_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "investigation_release_consent"
    elif consent_type == ConsentType.drug_alcohol_policy_receipt:
        pdf_bytes = pdf_service.generate_drug_alcohol_policy_receipt_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "drug_alcohol_policy_receipt"
    elif consent_type == ConsentType.sms_consent:
        pdf_bytes = pdf_service.generate_sms_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "sms_consent"
    else:  # all
        pdf_bytes = pdf_service.generate_all_consents_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
            license_number=license_number,
            license_state=license_state,
            company_name=company_name,
            license_expiration=license_expiration,
        )
        label = "all_consents"

    from src.utils.filename import sanitize_filename

    safe_name = driver_name.replace(" ", "_")
    filename = sanitize_filename(f"{safe_name}_{label}.pdf")

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ──────────────────────────────────────────────
# Screening & compliance endpoints
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/run-mvr",
    response_model=ScreeningRunResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="run_mvr",
    openapi_extra=agent_action(
        "order_mvr",
        brief="Orders a PAID MVR from the default provider. Ask first: name the cost and consent status; order only on a yes. Licence mismatch refused. Status: get_mvr_status.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def run_mvr(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    background_tasks: BackgroundTasks,
    confirm_license_number: ConfirmLicenseNumber = False,
) -> Any:
    """Initiate an MVR check using the carrier's configured default provider.
    Refused with 409 ``license_mismatch`` when the license number ordered on
    differs from the CDL on file: show the user both numbers, and pass
    ``confirm_license_number=true`` only once they confirm that number is right.

    Prefer ``POST .../mvr/tazworks/order`` or ``POST .../mvr/accusource/order``.
    Rejected when the carrier set ``default_providers.mvr`` to ``disabled``.
    """
    from fleetmule_core.services.provider_defaults import (
        require_mvr_enabled,
        resolve_default_providers,
    )

    # Fail before the delinquency/charge gate so a disabled carrier never
    # reaches billing.
    try:
        require_mvr_enabled(client.settings)
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    mvr_provider = resolve_default_providers(client.settings)["mvr"]

    if mvr_provider != "starpoint":
        # AccuSource/TazWorks never touch Redis or the CapSolver key — both
        # are StarPoint-only costs (the order claim / cookie cache /
        # login-cooldown breaker, and the captcha solver), so no other
        # provider should pay for a Redis connection or a settings read it
        # never uses.
        return await _run_mvr_and_debit(
            db,
            current_user=current_user,
            client=client,
            candidate=candidate,
            order_fn=hiring_service.run_mvr,
            # AccuSource/StarPoint are vendor-billed; only TazWorks draws
            # prepaid balance.
            charge=(mvr_provider == "tazworks"),
            license_confirmed=confirm_license_number,
            provider=mvr_provider,
        )

    if not _STARPOINT_IN_CORE:
        raise HTTPException(
            status_code=503,
            detail="Starpoint MVR ordering is not available on this deployment yet.",
        )

    starpoint_redis = _starpoint_redis_client()
    try:
        return await _run_mvr_and_debit(
            db,
            current_user=current_user,
            client=client,
            candidate=candidate,
            order_fn=functools.partial(
                hiring_service.run_mvr,
                redis=starpoint_redis,
                capsolver_api_key=_starpoint_capsolver_api_key(),
            ),
            charge=False,
            license_confirmed=confirm_license_number,
            provider="starpoint",
        )
    except _STARPOINT_ERRORS as exc:
        await _record_starpoint_order_failure(db, exc, candidate, current_user.id)
        _raise_starpoint_operation_error(exc)
    finally:
        if starpoint_redis is not None:
            await starpoint_redis.aclose()


@router.post(
    "/{candidate_id}/mvr/tazworks/order",
    response_model=ScreeningRunResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_tazworks_mvr",
    openapi_extra=agent_action(
        "order_mvr",
        brief="Orders a PAID TazWorks MVR. Only when the user names it, else run_mvr. Ask first: name the cost and consent status; order only on a yes.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def order_tazworks_mvr(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    confirm_license_number: ConfirmLicenseNumber = False,
) -> Any:
    """Order an MVR through TazWorks.
    Refused with 409 ``license_mismatch`` when the license number ordered on
    differs from the CDL on file: show the user both numbers, and pass
    ``confirm_license_number=true`` only once they confirm that number is right.

    Requires carrier ``default_providers.mvr`` to be ``tazworks``.
    """
    return await _run_mvr_and_debit(
        db,
        current_user=current_user,
        client=client,
        candidate=candidate,
        order_fn=hiring_service.order_tazworks_mvr,
        license_confirmed=confirm_license_number,
        provider="tazworks",
    )


@router.post(
    "/{candidate_id}/mvr/starpoint/order",
    response_model=ScreeningRunResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_starpoint_mvr",
    openapi_extra=agent_action(
        "order_mvr",
        brief="Orders a PAID StarPoint MVR. Only when the user names it, else run_mvr. Ask first: name the cost and consent status; order only on a yes.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def order_starpoint_mvr(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    confirm_license_number: ConfirmLicenseNumber = False,
) -> Any:
    """Order an MVR through StarPoint Screening.
    Refused with 409 ``license_mismatch`` when the license number ordered on
    differs from the CDL on file: show the user both numbers, and pass
    ``confirm_license_number=true`` only once they confirm that number is right.

    Requires carrier ``default_providers.mvr`` to be ``starpoint``.
    Vendor-billed: StarPoint charges the carrier's own card on file at order
    time — no Fleetmule prepaid debit, no ``ensure_can_charge`` gate — like
    ``order_accusource_mvr``.

    No request body: the applicant's name, date of birth, address and
    driver's license all come from the driver record, and StarPoint's
    years-of-history is fixed at 3 years (a product decision, not a carrier
    setting).
    """
    if not _STARPOINT_IN_CORE:
        # Advertised in the agent tool manifest at the current pin, so
        # degrade cleanly rather than ModuleNotFoundError → 500.
        raise HTTPException(
            status_code=503,
            detail="Starpoint MVR ordering is not available on this deployment yet.",
        )

    starpoint_redis = _starpoint_redis_client()
    try:
        return await _run_mvr_and_debit(
            db,
            current_user=current_user,
            client=client,
            candidate=candidate,
            # Redis backs the order claim, the cookie cache and the
            # login-cooldown breaker; the CapSolver key is per-deployment and
            # unreachable from core. Without threading both through here the
            # money path silently runs with none of the three.
            order_fn=functools.partial(
                hiring_service.order_starpoint_mvr,
                redis=starpoint_redis,
                capsolver_api_key=_starpoint_capsolver_api_key(),
            ),
            charge=False,
            license_confirmed=confirm_license_number,
            provider="starpoint",
        )
    except _STARPOINT_ERRORS as exc:
        await _record_starpoint_order_failure(db, exc, candidate, current_user.id)
        _raise_starpoint_operation_error(exc)
    finally:
        if starpoint_redis is not None:
            await starpoint_redis.aclose()


@router.get(
    "/{candidate_id}/mvr/accusource/prefill",
    response_model=AccuSourceMvrPrefillResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_accusource_mvr_prefill",
    openapi_extra=agent_brief(
        "Returns AccuSource MVR order-form defaults for the candidate and what is missing. Read-only; needs AccuSource as MVR provider. Order: order_accusource_mvr.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_accusource_mvr_prefill(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Return AccuSource MVR order form defaults for a candidate.

    Requires carrier ``default_providers.mvr`` to be ``accusource``.
    """
    from fleetmule_core.services.accusource_mvr_service import (
        build_accusource_mvr_prefill,
    )
    from fleetmule_core.services.provider_defaults import require_mvr_provider

    try:
        require_mvr_provider(
            getattr(client, "settings", None),
            expected="accusource",
        )
        prefill = await build_accusource_mvr_prefill(db, candidate)
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    from dataclasses import asdict

    return AccuSourceMvrPrefillResponse(**asdict(prefill))


@router.post(
    "/{candidate_id}/mvr/accusource/order",
    response_model=AccuSourceMvrOrderResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_accusource_mvr",
    openapi_extra=agent_action(
        "order_mvr",
        brief="Orders a PAID AccuSource MVR. Only when the user names it, else run_mvr. Ask first: name the cost and consent status; order only on a yes.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "AccuSource order form values (identity, address, licence); all optional. get_accusource_mvr_prefill returns what the candidate record supplies; send those, adjusted as the user directs.",
        },
    ),
)
async def order_accusource_mvr(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: AccuSourceMvrOrderBody | None = Body(default=None),
    confirm_license_number: ConfirmLicenseNumber = False,
) -> Any:
    """Order an MVR through AccuSource SourceDirect V2.
    Refused with 409 ``license_mismatch`` when the license number ordered on
    differs from the CDL on file: show the user both numbers, and pass
    ``confirm_license_number=true`` only once they confirm that number is right.

    Requires carrier ``default_providers.mvr`` to be ``accusource``.
    AccuSource is billed by the vendor — no Fleetmule prepaid debit.

    Optional body supplies full-profile subject overrides from the
    AccuSource MVR prefill form. Profile edits are persisted only when
    ``save_to_fleetmule`` is true.

    Returns the updated candidate, AccuSource MVR create-profile
    request/response (SSN redacted), and resolved catalog fields.
    """
    from datetime import date as date_cls

    from fleetmule_core.services.accusource_mvr_service import (
        AccuSourceMvrOrderOptions,
    )

    options = None
    save_to_fleetmule = False
    if body is not None:
        save_to_fleetmule = bool(body.save_to_fleetmule)
        dob = None
        if body.dob:
            try:
                dob = date_cls.fromisoformat(body.dob.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="dob must be YYYY-MM-DD",
                ) from exc
        options = AccuSourceMvrOrderOptions(
            first_name=body.first_name,
            middle_name=body.middle_name,
            no_middle_flag=body.no_middle_flag,
            last_name=body.last_name,
            suffix=body.suffix,
            dob=dob,
            ssn=body.ssn,
            no_ssn_flag=body.no_ssn_flag,
            identification_country=body.identification_country,
            country_identification_number=body.country_identification_number,
            gender=body.gender,
            mothers_maiden_name=body.mothers_maiden_name,
            email=body.email,
            daytime_phone=body.daytime_phone,
            evening_phone=body.evening_phone,
            street_address=body.street_address,
            city=body.city,
            state=body.state,
            zip_postal=body.zip_postal,
            license_number=body.license_number,
            license_state=body.license_state,
        )
    try:
        result = await hiring_service.order_accusource_mvr(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            options=options,
            save_to_fleetmule=save_to_fleetmule,
            **_license_confirmation(confirm_license_number),
        )
    except _LICENSE_MISMATCH_ERRORS as exc:
        await _raise_license_mismatch(
            exc,
            db=db,
            candidate=candidate,
            actor=current_user,
            screening_type="mvr",
            provider="accusource",
        )
    except DomainValidationError as exc:
        from src.services.order_failure_events import (
            record_order_failed_from_exception,
        )

        await record_order_failed_from_exception(
            db, exc, candidate, actor_user_id=current_user.id
        )
        _raise_domain_error(exc)

    extras = getattr(result, "_accusource_order_extras", None) or {}
    return AccuSourceMvrOrderResponse(
        candidate=result,
        accusource_request=extras.get("accusource_request") or {},
        accusource_response=extras.get("accusource_response"),
        mvr_service_id=extras.get("mvr_service_id"),
        drug_service_id=extras.get("drug_service_id"),
        accounting_code=extras.get("accounting_code"),
        accounting_code_id=extras.get("accounting_code_id"),
    )


async def _run_mvr_and_debit(
    db: AsyncSession,
    *,
    current_user: Any,
    client: Any,
    candidate: Any,
    order_fn,
    charge: bool = True,
    license_confirmed: bool = False,
    provider: str | None = None,
) -> Any:
    """Shared order + optional prepaid debit for provider-specific MVR endpoints.

    ``charge=True`` (TazWorks): enforce delinquency gate and debit prepaid balance.
    ``charge=False`` (AccuSource): place the order only — vendor bills separately.
    ``license_confirmed`` is the route's ``confirm_license_number``.
    """
    if charge:
        await ensure_can_charge(db, client.id)
    try:
        result = await order_fn(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            **_license_confirmation(license_confirmed),
        )
    except _LICENSE_MISMATCH_ERRORS as exc:
        await _raise_license_mismatch(
            exc,
            db=db,
            candidate=candidate,
            actor=current_user,
            screening_type="mvr",
            provider=provider,
        )
    except DomainValidationError as exc:
        # A provider-stage failure carries a tag from core (P4R-12); record it
        # as ``screening_order_failed`` before answering the error. A plain
        # validation error (consents, a missing field) carries none.
        from src.services.order_failure_events import (
            record_order_failed_from_exception,
        )

        await record_order_failed_from_exception(
            db, exc, candidate, actor_user_id=current_user.id
        )
        _raise_domain_error(exc)
    alert = None
    if charge:
        alert = await _debit_screening(
            db,
            client_id=client.id,
            candidate=candidate,
            kind="mvr",
            actor=current_user,
            reference=getattr(candidate, "mvr_order_id", None),
        )
    out = ScreeningRunResult.model_validate(result)
    out.balance_alert = alert
    return out


@router.post(
    "/{candidate_id}/run-background-check",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="run_background_check",
    openapi_extra=agent_action(
        "other",
        brief="Orders a PAID Checkr check. Needs licence no./state and a SUBMITTED application. Ask first: name the cost and consent status; order only on a yes.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def run_background_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Initiate a background check."""
    from fleetmule_core.integrations.checkr import get_checkr_service
    from fleetmule_core.models.driver import ApplicationStatus

    if not candidate.license_number or not candidate.license_state:
        raise HTTPException(
            status_code=400,
            detail="Driver license number and state are required for background check",
        )

    if candidate.application_status != ApplicationStatus.submitted:
        raise HTTPException(
            status_code=400,
            detail="Application must be submitted before running background check",
        )

    checkr_service = get_checkr_service()
    try:
        result = await checkr_service.initiate_background_check(candidate)
    except Exception as exc:
        logger.error(
            "checkr_background_check_failed", candidate_id=candidate.id, error=str(exc)
        )
        raise HTTPException(
            status_code=502,
            detail="Background check service is unavailable. Please try again later.",
        ) from None

    candidate.checkr_candidate_id = result["candidate_id"]
    candidate.checkr_report_id = result["report_id"]
    candidate.checkr_background_status = "pending"
    candidate.checkr_ordered_at = datetime.now(UTC)
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="background_check_initiated",
        description=f"Background check initiated by {user_display_name(current_user)}",
        metadata_={"report_id": result.get("report_id"), "status": "pending"},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/run-clearinghouse-check",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="query_clearinghouse_check",
    openapi_extra=agent_action(
        "run_clearinghouse",
        brief="PAID Clearinghouse query. Limited needs candidate consent (400 if missing). Ask first (cost, consent); yes to order. Poll: get_clearinghouse_check_status",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {query_type: 'limited' (default; billed, needs the candidate's consent on file) or 'full'; employer_id: carrier id, default the candidate's own carrier}.",
        },
    ),
)
async def query_clearinghouse_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    body: ClearinghouseQueryRequest | None = None,
) -> Any:
    """Run an FMCSA Clearinghouse check for this candidate.

    Answers 409 for a full query while an earlier full query is still open at
    FMCSA (waiting on driver consent): a second one sends the driver a second
    consent request. Cancel it with cancel_clearinghouse_check first.

    Runs as a background job on a dedicated queue. Returns 202 Accepted with
    a task ID that can be polled for status.
    """
    missing_fields: list[str] = []
    if not candidate.license_number or not candidate.license_state:
        missing_fields.append("license number and state")
    if not candidate.date_of_birth:
        missing_fields.append("date of birth")

    if missing_fields:
        raise HTTPException(
            status_code=400,
            detail=(
                "Driver "
                + " and ".join(missing_fields)
                + " are required for a Clearinghouse check"
            ),
        )

    from src.settings.settings import get_settings as _get_settings

    ch_cfg = _get_settings().fmcsa_clearinghouse
    if not (ch_cfg.email and ch_cfg.password and ch_cfg.totp_secret):
        raise HTTPException(
            status_code=503,
            detail="Clearinghouse checks aren't available for this account yet. Contact Fleetmule support.",
        )

    query_type = body.query_type if body else ClearinghouseQueryType.limited

    # Only limited queries are billed; block them when the owner is restricted.
    if query_type == ClearinghouseQueryType.limited:
        await ensure_can_charge(db, candidate.client_id)

    if query_type == ClearinghouseQueryType.limited:
        app = await candidate.get_application(db)
        if not app or not app.clearinghouse_consent:
            raise HTTPException(
                status_code=400,
                detail="Clearinghouse consent is required from the candidate before running a Limited Query",
            )

    # The FMCSA querying employer for a hire is the carrier hiring the driver.
    # employer_id is accepted only as that carrier: the query runs on one
    # platform-wide login, so any other id files it under someone else's
    # employer account.
    from fleetmule_core.models.carrier import Carrier

    if body and body.employer_id not in (None, candidate.client_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "employer_id must be this candidate's carrier; omit it to use "
                "that carrier"
            ),
        )
    employer = await Carrier.find(db, candidate.client_id)
    if not employer:
        raise HTTPException(status_code=404, detail="Employer carrier not found")

    employer_usdot = (employer.usdot_number or "").strip()
    if not employer_usdot:
        # Without a USDOT we cannot select the correct employer in the FMCSA
        # dropdown, and the query would otherwise be filed under the WRONG
        # employer (the first option in the list). Fail fast with a clear,
        # actionable message instead.
        raise HTTPException(
            status_code=400,
            detail=(
                f"Carrier '{employer.name}' has no USDOT number on file. "
                "Add the carrier's USDOT number before running a Clearinghouse "
                "query so it is filed under the correct FMCSA employer account."
            ),
        )

    # Core sets DB status AND enqueues the Celery task in one call.
    try:
        candidate, task_id = await hiring_service.dispatch_clearinghouse_check(
            db,
            actor=current_user,
            client_id=candidate.client_id,
            candidate=candidate,
            query_type=query_type,
            employer_usdot=employer_usdot,
        )
    except DomainConflict as exc:
        # A full query is still open at FMCSA — nothing was written or queued.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if task_id is None:
        raise HTTPException(
            status_code=503,
            detail="Clearinghouse queue is unavailable, please retry shortly",
        )

    # Debit the carrier-owner's prepaid balance for a limited query (never
    # blocks the dispatch). Full queries are not billed through this path.
    alert: BalanceAlert | None = None
    if query_type == ClearinghouseQueryType.limited:
        alert = await _debit_screening(
            db,
            client_id=candidate.client_id,
            candidate=candidate,
            kind="ch",
            actor=current_user,
            reference=task_id,
        )

    return JSONResponse(
        status_code=202,
        content={
            "task_id": task_id,
            "status": ClearinghouseSubmissionStatus.dispatched.value,
            "message": f"Clearinghouse {query_type.value} check dispatched",
            "balance_alert": alert.model_dump() if alert else None,
        },
    )


@router.get(
    "/{candidate_id}/run-clearinghouse-check/{task_id}/status",
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    response_model=ClearinghouseTaskStatusResponse,
    operation_id="get_clearinghouse_check_status",
    openapi_extra=agent_brief(
        "Polls a queued Clearinghouse query by task_id: pending, running, completed, failed (with error) or retrying. The stored result: get_clearinghouse_status.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "task_id": "Task id returned by query_clearinghouse_check or retry_clearinghouse_check.",
        },
    ),
)
async def get_clearinghouse_check_status(
    current_user: CurrentUser,
    candidate: CandidateDep,
    task_id: str,
) -> Any:
    """Poll the status of a dispatched Clearinghouse check."""
    from celery.result import AsyncResult

    from src.workers.tasks.clearinghouse_browser import (
        _sanitize_clearinghouse_error,
    )

    result = AsyncResult(task_id)
    if result.state == "PENDING":
        return {"task_id": task_id, "status": "pending"}
    if result.state == "STARTED":
        return {"task_id": task_id, "status": "running"}
    if result.state == "SUCCESS":
        return {"task_id": task_id, "status": "completed"}
    if result.state == "FAILURE":
        # Celery FAILURE state stores the raised exception as result.result —
        # this can be a raw Playwright/automation error (selectors, call
        # logs, URLs) that must never reach the API response. Sanitize it
        # the same way as the persisted CandidateActivity/driver fields.
        return {
            "task_id": task_id,
            "status": "failed",
            "error": _sanitize_clearinghouse_error(str(result.result)),
        }
    if result.state == "RETRY":
        return {"task_id": task_id, "status": "retrying"}
    return {"task_id": task_id, "status": result.state.lower()}


@router.post(
    "/{candidate_id}/clearinghouse-retry",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="retry_clearinghouse_check",
    openapi_extra=agent_action(
        "run_clearinghouse",
        brief="Re-queues an errored or stale PAID Clearinghouse query. Limited needs consent (400 if missing). Ask first; yes to order. Stop: cancel_clearinghouse_check",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {query_type: 'limited' or 'full'}; omit to retry the type last used (default limited).",
        },
    ),
)
async def retry_clearinghouse_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    body: ClearinghouseQueryRequest | None = None,
) -> Any:
    """Retry a failed or stuck Clearinghouse check. Returns 202 Accepted.

    Answers 409 when the check is not retryable, including a full query still
    open at FMCSA (waiting on driver consent, however long): cancel it with
    cancel_clearinghouse_check first.
    """
    # --- Pre-checks (mirror the primary dispatch endpoint's order) ---

    # 1. Missing driver fields check (cheapest, no external deps)
    missing_fields: list[str] = []
    if not candidate.license_number or not candidate.license_state:
        missing_fields.append("license number and state")
    if not candidate.date_of_birth:
        missing_fields.append("date of birth")

    if missing_fields:
        raise HTTPException(
            status_code=400,
            detail=(
                "Driver "
                + " and ".join(missing_fields)
                + " are required for a Clearinghouse check"
            ),
        )

    # 2. FMCSA credential config check
    from src.settings.settings import get_settings as _get_settings

    ch_cfg = _get_settings().fmcsa_clearinghouse
    if not (ch_cfg.email and ch_cfg.password and ch_cfg.totp_secret):
        raise HTTPException(
            status_code=503,
            detail="Clearinghouse checks aren't available for this account yet. Contact Fleetmule support.",
        )

    query_type_override = body.query_type if body and body.query_type else None

    # 3. Consent check for limited queries only — mirror dispatch endpoint
    effective_query_type = (
        query_type_override
        or candidate.clearinghouse_query_type
        or ClearinghouseQueryType.limited
    )
    if effective_query_type == ClearinghouseQueryType.limited:
        app = await candidate.get_application(db)
        if not app or not app.clearinghouse_consent:
            raise HTTPException(
                status_code=400,
                detail="Clearinghouse consent is required from the candidate before running a Limited Query",
            )

    try:
        (
            candidate,
            resolved_qt,
            task_id,
        ) = await hiring_service.retry_clearinghouse_check(
            db,
            actor=current_user,
            client_id=candidate.client_id,
            candidate=candidate,
            query_type=query_type_override,
        )
    except (DomainValidationError, DomainConflict) as exc:
        # Core raises ValidationError for non-retryable state (not missing
        # fields -- those are now caught by the pre-check above with 400) and
        # Conflict for a full query still open at FMCSA.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if task_id is None:
        raise HTTPException(
            status_code=503,
            detail="Clearinghouse queue is unavailable, please retry shortly",
        )

    logger.info(
        "clearinghouse_check_retried",
        driver_id=candidate.id,
        query_type=str(resolved_qt),
        task_id=task_id,
        user_id=current_user.id,
    )

    return JSONResponse(
        status_code=202,
        content={
            "task_id": task_id,
            "status": ClearinghouseSubmissionStatus.dispatched.value,
            "message": f"Clearinghouse {resolved_qt.value} check retry dispatched",
        },
    )


@router.post(
    "/{candidate_id}/clearinghouse-cancel",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="cancel_clearinghouse_check",
    openapi_extra=agent_action(
        "other",
        brief="Cancels an in-flight Clearinghouse query and resets it so it can be re-run; also cancels at FMCSA if already recorded. Confirm first. Refused if none in flight.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional. {query_type: 'limited' or 'full'}: which query to cancel; omit to cancel the one in flight.",
        },
    ),
)
async def cancel_clearinghouse_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    body: ClearinghouseQueryRequest | None = None,
) -> Any:
    """Cancel an in-flight Clearinghouse check or a full query open at FMCSA.

    "Open at FMCSA" includes a full query whose tracking stopped (status error,
    result pending): it is still waiting on the driver there.

    Cancels the running background job (best-effort) and resets the
    cancelled query type so it can be re-run. When the query was already
    recorded at FMCSA, a portal-side cancel runs in the background;
    ``portal_cancel_pending`` reflects whether that job is still running.
    Returns 200 OK.
    """
    query_type_override = body.query_type if body and body.query_type else None

    try:
        (
            candidate,
            resolved_qt,
            portal_cancel_pending,
        ) = await hiring_service.cancel_clearinghouse_check(
            db,
            actor=current_user,
            client_id=candidate.client_id,
            candidate=candidate,
            query_type=query_type_override,
        )
    except DomainValidationError as exc:
        # No in-flight check to cancel.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    logger.info(
        "clearinghouse_check_cancelled",
        driver_id=candidate.id,
        query_type=str(resolved_qt),
        portal_cancel_pending=portal_cancel_pending,
        user_id=current_user.id,
    )

    message = (
        f"Clearinghouse {resolved_qt.value} check cancelled — "
        "cancelling the query on the FMCSA Clearinghouse portal…"
        if portal_cancel_pending
        else f"Clearinghouse {resolved_qt.value} check cancelled"
    )
    return {
        "status": "cancelled",
        "portal_cancel_pending": portal_cancel_pending,
        "message": message,
    }


# ──────────────────────────────────────────────
# Verification status GET endpoints
# ──────────────────────────────────────────────


@router.get(
    "/{candidate_id}/mvr",
    response_model=VerificationResult,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_mvr_status",
    openapi_extra=agent_brief(
        "Returns the stored MVR status, result, order and completion times and report link. Reads the saved record; refresh_mvr_status polls the provider.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_mvr_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Get current MVR verification status."""
    return VerificationResult(
        verification_type="mvr",
        status=candidate.mvr_status,
        result=candidate.mvr_result,
        requested_at=candidate.mvr_ordered_at,
        completed_at=candidate.mvr_completed_at,
        report_url=candidate.mvr_report_url,
    )


@router.post(
    "/{candidate_id}/refresh-mvr",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="refresh_mvr_status",
    openapi_extra=agent_action(
        "update_driver",
        brief="Polls the MVR provider for the latest status of the order and saves it. Orders nothing new; may cost nothing. Reading it: get_mvr_status.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def refresh_mvr_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Poll the MVR provider for the latest order status and update the DB."""
    if not candidate.mvr_order_id:
        raise HTTPException(status_code=400, detail="No MVR order to refresh")

    if (
        candidate.mvr_status not in (None, "pending")
        and candidate.mvr_report_document_id
    ):
        # Already terminal AND PDF already attached — nothing to do.
        # If the status is terminal but mvr_report_document_id is still None
        # (e.g., the PDF attach failed on the webhook postback), we fall through
        # so the user-initiated poll can retry attaching the PDF.
        return candidate

    provider = (candidate.mvr_provider or "").strip().lower()

    if provider == "tazworks":
        # Seen live (Sky Express, 2026-09-17): a pending MVRCheck.com order
        # from before that service became unavailable can no longer be
        # looked up — the status call answers 403 and this route answered
        # 502, which the web renders as a red failure with no way out. Say
        # what happened and what to do instead. The carrier's *current*
        # provider is what they should re-order with; a carrier still set
        # to tazworks gets the same guidance.
        from fleetmule_core.models.carrier import Carrier as _Carrier
        from fleetmule_core.services.provider_defaults import (
            resolve_default_providers,
        )

        carrier = await _Carrier.find(db, candidate.client_id)
        active = resolve_default_providers(carrier.settings if carrier else None)["mvr"]
        if active != "tazworks":
            raise HTTPException(
                status_code=409,
                detail=(
                    "This MVR order was placed with MVRCheck.com, which is "
                    "temporarily unavailable, so its status can no longer be "
                    "retrieved. Cancel the stale order on the MVR step and "
                    "re-run the MVR with your current provider."
                ),
            )

    if provider == "starpoint":
        from fleetmule_core.integrations.starpoint.failures import (
            StarpointOperationError,
        )
        from fleetmule_core.services.mvr_service.starpoint_provider import (
            build_starpoint_mvr_service,
        )
        from fleetmule_core.services.screening_account_service import (
            ScreeningAccountError,
        )

        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        starpoint_redis = _starpoint_redis_client()
        try:
            try:
                service = await build_starpoint_mvr_service(
                    db,
                    candidate.client_id,
                    redis=starpoint_redis,
                    capsolver_api_key=_starpoint_capsolver_api_key(),
                )
            except ScreeningAccountError as exc:
                raise HTTPException(status_code=400, detail=exc.message) from exc

            try:
                status_row = await service.get_order_status(candidate.mvr_order_id)
            except StarpointOperationError as exc:
                _raise_starpoint_operation_error(exc)

            await complete_starpoint_mvr(
                db, candidate, status_row=status_row, service=service
            )
            return candidate
        finally:
            if starpoint_redis is not None:
                await starpoint_redis.aclose()

    from fleetmule_core.services.mvr_service import get_mvr_service

    if provider == "accusource":
        from fleetmule_core.integrations.accusource import (
            AccuSourceCredentialsError,
            build_accusource_client,
        )
        from fleetmule_core.services.mvr_service.accusource_provider import (
            AccuSourceMVRService,
        )

        try:
            mvr_service = AccuSourceMVRService(
                client=await build_accusource_client(db, candidate.client_id)
            )
        except AccuSourceCredentialsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        mvr_service = get_mvr_service(candidate.mvr_provider)
    try:
        status_data = await mvr_service.get_order_status(candidate.mvr_order_id)
    except (ValueError, NotImplementedError) as exc:
        # Relay the upstream reason only where it has been through
        # ``format_accusource_error`` — "Profile Not Found For Company." is
        # what the recruiter needs here, and it is already redacted. Every
        # other provider's ValueError text is unvetted, so it stays generic.
        detail = "Unable to fetch status from MVR provider"
        if isinstance(exc, ValueError) and str(exc).startswith(
            ACCUSOURCE_MESSAGE_PREFIX
        ):
            detail = str(exc)
        raise HTTPException(status_code=502, detail=detail) from None

    report_url: str | None = None

    if provider == "accusource":
        from fleetmule_core.integrations.accusource.client import AccuSourceClient

        from src.services.accusource_drug_tracking import (
            mvr_orders_from_profile,
            orders_verdict,
        )

        normalized, report_url = AccuSourceClient.normalize_mvr_status(
            status_data if isinstance(status_data, dict) else {}
        )
        # The profile's status says it finished, not how: a profile whose MVR
        # order was cancelled completes too, and its report is empty. The
        # order's own status decides.
        mvr_orders = mvr_orders_from_profile(status_data)
        verdict = orders_verdict(mvr_orders) if mvr_orders else None
        if verdict == "cancelled":
            normalized = "cancelled"
        elif verdict == "completed" and normalized == "pending":
            normalized = "report_ready"
        # report_ready = processing finished (PDF may be available); clear =
        # adjudicated pass. Both warrant PDF attach attempts.
        is_complete = normalized in ("clear", "report_ready")
        raw_status = normalized
    else:
        # TazWorks: nested orderDetail or flat webhook-shaped payload
        order_detail = status_data.get("orderDetail") or {}
        raw_status = (
            (order_detail.get("status") or status_data.get("orderStatus") or "")
            .strip()
            .lower()
        )

        STATUS_MAP: dict[str, str] = {
            "new": "pending",
            "pending": "pending",
            "app-pending": "pending",
            "app-ready": "pending",
            "dispatched qc": "pending",
            "draft": "pending",
            "end-user": "pending",
            "pre-pull": "pending",
            "pending review": "pending",
            "qa review": "pending",
            "client message": "pending",
            "archived": "pending",
            "complete": "clear",
            "internal-error": "error",
            "canceled": "cancelled",
            "cancelled": "cancelled",
        }
        normalized = STATUS_MAP.get(raw_status, "pending")
        is_complete = raw_status == "complete"
        report_url = (
            order_detail.get("reportUrl") or status_data.get("reportUrl") or None
        )

    candidate.mvr_status = normalized
    if normalized == "clear":
        candidate.mvr_result = "pass"
    elif normalized == "report_ready":
        # Processing finished; leave mvr_result for AI / human adjudication.
        pass
    elif normalized in ("error", "cancelled"):
        candidate.mvr_result = None
    elif normalized != "pending":
        candidate.mvr_result = "review"
    if report_url:
        candidate.mvr_report_url = report_url
    if is_complete:
        candidate.mvr_completed_at = datetime.now(UTC)
    await candidate.save(db)

    # Credit back the MVR charge when the order failed. The debit was taken at
    # placement time ("pending"), so an error/cancelled terminal status means the
    # owner paid for nothing — refund it. Idempotent, so re-polling a terminal
    # error (this endpoint keeps polling until a PDF is attached) and the
    # concurrent TazWorks webhook never double-refund.
    if normalized in ("error", "cancelled"):
        from fleetmule_core.models.billing import LedgerEntryType  # noqa: PLC0415
        from fleetmule_core.services.billing import balance_service  # noqa: PLC0415

        try:
            await balance_service.refund_screening(
                db,
                entry_type=LedgerEntryType.mvr,
                reference=candidate.mvr_order_id,
                description=f"MVR {normalized} — automatic refund",
                created_by=current_user.id,
            )
        except Exception:
            logger.warning(
                "mvr_refund_failed",
                driver_id=candidate.id,
                order_guid=candidate.mvr_order_id,
                exc_info=True,
            )

    # Attempt to fetch + attach the MVR PDF report. Non-fatal on failure.
    # Guard against re-delivery: skip if a document is already attached.
    if is_complete and not candidate.mvr_report_document_id:
        try:
            from fleetmule_core.services.screening_report_service import (
                attach_screening_report,
            )

            pdf_bytes = await mvr_service.get_order_report_pdf(candidate.mvr_order_id)
            if pdf_bytes:
                filename = f"MVR_{candidate.last_name}_{candidate.mvr_order_id}.pdf"
                _, doc_id = await attach_screening_report(
                    db,
                    candidate,
                    pdf_bytes,
                    document_type=MVR_REPORT_DOC_TYPE,
                    filename=filename,
                    uploaded_by_id=str(current_user.id),  # user-initiated poll
                )
                candidate.mvr_report_document_id = doc_id
                await candidate.save(db)
        except Exception as exc:
            logger.error(
                "mvr_pdf_attach_failed",
                driver_id=candidate.id,
                order_guid=candidate.mvr_order_id,
                error=str(exc),
            )

    return candidate


@router.get(
    "/{candidate_id}/background-check",
    response_model=VerificationResult,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_background_check_status",
    openapi_extra=agent_brief(
        "Returns the stored Checkr background-check status, result, order time and dashboard link. Orders nothing: run_background_check orders.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_background_check_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Get current background check verification status."""
    report_url = None
    if candidate.checkr_report_id:
        report_url = (
            f"https://dashboard.checkr.com/reports/{candidate.checkr_report_id}"
        )

    return VerificationResult(
        verification_type="background_check",
        status=candidate.checkr_background_status,
        result=candidate.checkr_background_result,
        requested_at=candidate.checkr_ordered_at,
        report_url=report_url,
    )


@router.get(
    "/{candidate_id}/clearinghouse",
    response_model=VerificationResult,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_clearinghouse_status",
    openapi_extra=agent_brief(
        "Returns the stored Clearinghouse status, result and dates. A query still running: get_clearinghouse_check_status. New query: query_clearinghouse_check.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_clearinghouse_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Get current FMCSA Clearinghouse query status."""
    return VerificationResult(
        verification_type="clearinghouse",
        status=candidate.clearinghouse_submission_status
        or candidate.clearinghouse_status,
        result=candidate.clearinghouse_result or candidate.clearinghouse_status,
        requested_at=candidate.clearinghouse_requested_at
        or candidate.clearinghouse_queried_at,
        completed_at=candidate.clearinghouse_completed_at,
    )


@router.post(
    "/{candidate_id}/cdl-review",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="cdl_review",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records the CDL review verdict, verified or failed, with notes. Verified may auto-send the insurance notice and auto-advance the stage. AI route: ai_cdl_review.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "status": "verified or failed: the user's verdict on the candidate's CDL. Do not decide it yourself; ai_cdl_review is the AI route.",
            "notes": "Why it was verified or failed; saved on the candidate.",
        },
    ),
)
async def cdl_review(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: CdlReviewUpdate,
) -> Any:
    """Record CDL review result."""
    return await hiring_service.record_cdl_review(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        status=body.status,
        notes=body.notes,
    )


# ──────────────────────────────────────────────
# Insurance Notification
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/send-insurance-notification",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="send_insurance_notification",
    openapi_extra=agent_action(
        "send_external_message",
        brief="EMAILS the carrier's insurance contacts a new-hire notice now; each call re-sends. Needs contacts set up. Reply: record_insurance_response.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "contact_ids": "Optional list of insurance-contact ids to notify; omit to notify all contacts on the carrier.",
        },
    ),
)
async def send_insurance_notification(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: SendInsuranceNotificationRequest = SendInsuranceNotificationRequest(),
) -> Any:
    """Send insurance notification emails for a candidate.

    Every insurance contact on the carrier is emailed unless ``contact_ids``
    names the ones to notify.
    """
    try:
        result = await hiring_service.send_insurance_notification(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            contact_ids=body.contact_ids,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None
    await db.commit()
    return result


@router.post(
    "/{candidate_id}/record-insurance-response",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="record_insurance_response",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records the insurer's answer for the candidate, confirmed or declined. Sends nothing. Notice first: send_insurance_notification.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "result": "confirmed or declined: what the insurance company answered.",
            "notes": "What the insurer said or who answered; saved as the response.",
        },
    ),
)
async def record_insurance_response(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: InsuranceNotificationResponseRequest,
) -> Any:
    """Record insurance company's response for a candidate."""
    try:
        result = await hiring_service.record_insurance_response(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            result=body.result,
            notes=body.notes,
        )
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None
    await db.commit()
    return result


# ──────────────────────────────────────────────
# Drug Test Scheduling & Results
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/drug-test/medstop/login",
    response_model=MedStopLoginTestResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="test_medstop_login",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Checks the carrier's MedStop credentials by logging in. Changes nothing, orders nothing. Needs MedStop as the drug-test provider.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def test_medstop_login(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
) -> MedStopLoginTestResponse:
    """Probe MedStop login using carrier credentials.

    Temporary Phase-1 wiring for the Drug Test step — confirms credentials
    and portal reachability before later schedule/search steps.
    """
    from fleetmule_core.integrations.medstop.client import MedStopLoginError
    from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_session_cache_from_settings,
    )

    ensure_medstop_is_selected(client)

    logger = structlog.get_logger()
    try:
        from fleetmule_core.integrations.medstop.auth import authenticate_carrier

        session_cache = medstop_session_cache_from_settings(settings)
        auth = await authenticate_carrier(
            db,
            client.id,
            session_cache=session_cache,
            force_refresh=True,
        )
        message = (
            f"MedStop login succeeded "
            f"(source={auth.credential_source}, mid={auth.session.mid or 'n/a'})."
        )
        logger.info(
            "medstop_login_probe_success",
            client_id=client.id,
            candidate_id=candidate.id,
            actor_id=current_user.id,
            credential_source=auth.credential_source,
            mid=auth.session.mid,
        )
        return MedStopLoginTestResponse(
            success=True,
            message=message,
            category=None,
            credential_source=auth.credential_source,
            expires_at=auth.session.expires_at,
            mid=auth.session.mid,
        )
    except MedStopCredentialsError as exc:
        logger.warning(
            "medstop_login_probe_missing_credentials",
            client_id=client.id,
            candidate_id=candidate.id,
            detail=exc.summary.detail,
        )
        return MedStopLoginTestResponse(
            success=False,
            message=exc.summary.detail,
            category=exc.summary.category,
        )
    except MedStopLoginError as exc:
        logger.warning(
            "medstop_login_probe_failed",
            client_id=client.id,
            candidate_id=candidate.id,
            category=exc.summary.category,
            detail=exc.summary.detail,
            evidence=exc.summary.evidence,
        )
        return MedStopLoginTestResponse(
            success=False,
            message=exc.summary.detail,
            category=exc.summary.category,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "medstop_login_probe_unexpected_error",
            client_id=client.id,
            candidate_id=candidate.id,
            error=str(exc),
        )
        return MedStopLoginTestResponse(
            success=False,
            message="Unexpected MedStop login error; it was logged.",
            category="unknown",
        )


@router.post(
    "/{candidate_id}/drug-test/medstop/find-applicant",
    response_model=MedStopFindApplicantResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="find_medstop_applicant",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Searches MedStop by the candidate's last name, confirms by CDL, and returns their MedStop applicant id. Read-only. Not found: register_medstop_applicant.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def find_medstop_applicant(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
) -> MedStopFindApplicantResponse:
    """Login to MedStop, search by the candidate's CDL, and resolve the match.

    Phase 2 of drug-test scheduling. Authenticated MedStop calls use
    ``Authorization: Bearer <access_token>`` from the login response.
    """
    from fleetmule_core.services.medstop_service import find_applicant_for_candidate

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_session_cache_from_settings,
    )
    from src.schemas.candidate import MedStopApplicantMatchItem

    ensure_medstop_is_selected(client)

    logger = structlog.get_logger()
    session_cache = medstop_session_cache_from_settings(settings)

    result = await find_applicant_for_candidate(
        db,
        client.id,
        candidate,
        session_cache=session_cache,
        force_refresh=False,
    )

    logger.info(
        "medstop_find_applicant_endpoint",
        client_id=client.id,
        candidate_id=candidate.id,
        actor_id=current_user.id,
        status=result.status,
        category=result.category,
        applicant_id=result.applicant_id,
        match_count=len(result.matches),
    )
    if result.status in ("login_failed", "missing_credentials", "error", "ambiguous"):
        logger.warning(
            "medstop_find_applicant_needs_attention",
            client_id=client.id,
            candidate_id=candidate.id,
            status=result.status,
            message=result.message,
            category=result.category,
        )

    return MedStopFindApplicantResponse(
        status=result.status,
        message=result.message,
        category=result.category,
        credential_source=result.credential_source,
        applicant_id=result.applicant_id,
        employee=result.employee,
        license=result.license,
        matches=[
            MedStopApplicantMatchItem(
                id=m.id,
                employee=m.employee,
                license=m.license or None,
                city=m.city or None,
                state=m.state or None,
                status=m.status or None,
            )
            for m in result.matches
        ],
        name_mismatch=result.name_mismatch,
        candidate_name=result.candidate_name,
    )


@router.get(
    "/{candidate_id}/drug-test/medstop/registration-prefill",
    response_model=MedStopRegistrationPrefillResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_medstop_registration_prefill",
    openapi_extra=agent_brief(
        "Returns MedStop new-applicant form defaults built from the candidate's record, plus missing required fields. Read-only; register_medstop_applicant submits it.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_medstop_registration_prefill(
    db: AsyncSessionDep,
    client: ClientDep,
    candidate: CandidateDep,
) -> MedStopRegistrationPrefillResponse:
    """Return FleetMule defaults for the MedStop New Applicant registration form."""
    from fleetmule_core.services.medstop_service import build_registration_prefill

    from src.api.medstop.helpers import ensure_medstop_is_selected

    ensure_medstop_is_selected(client)

    prefill = await build_registration_prefill(db, candidate)
    return MedStopRegistrationPrefillResponse(
        lname=prefill.lname,
        fname=prefill.fname,
        mname=prefill.mname,
        birthdate=prefill.birthdate,
        gender=prefill.gender if prefill.gender in ("MALE", "FEMALE") else "MALE",
        ssn_last_four=prefill.ssn_last_four,
        address=prefill.address,
        address1=prefill.address1,
        zip=prefill.zip,
        city=prefill.city,
        state=prefill.state,
        country=prefill.country,
        phone1=prefill.phone1,
        email=prefill.email,
        emergencycontact=prefill.emergencycontact,
        license=prefill.license,
        licensestate=prefill.licensestate,
        licenseclass=prefill.licenseclass,
        licenseexpiration=prefill.licenseexpiration,
        medexpiration=prefill.medexpiration,
        missing_required=prefill.missing_required,
        field_gaps=[
            {
                "key": g.key,
                "label": g.label,
                "missing_on": g.missing_on,
            }
            for g in prefill.field_gaps
        ],
    )


@router.post(
    "/{candidate_id}/drug-test/medstop/validate-zip",
    response_model=MedStopZipLookupResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="validate_medstop_zip",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Looks up city and state for a ZIP in MedStop, to validate an address before registering an applicant. Read-only despite POST.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "zip": "ZIP or postal code to look up, e.g. 75201.",
            "country": "Two-letter country code, default US.",
        },
    ),
)
async def validate_medstop_zip(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    body: MedStopZipLookupRequest,
) -> MedStopZipLookupResponse:
    """Look up city/state for a ZIP via MedStop ``GET /location/zip/{zip}/{country}``."""
    from fleetmule_core.integrations.medstop.client import (
        MedStopApiError,
        MedStopLoginError,
    )
    from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError
    from fleetmule_core.services.medstop_service import lookup_zip_for_carrier

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_error_response,
        medstop_session_cache_from_settings,
    )

    ensure_medstop_is_selected(client)

    logger = structlog.get_logger()
    try:
        result = await lookup_zip_for_carrier(
            db,
            client.id,
            body.zip,
            country=body.country or "US",
            session_cache=medstop_session_cache_from_settings(settings),
        )
    except (MedStopCredentialsError, MedStopLoginError, MedStopApiError) as exc:
        if isinstance(exc, MedStopApiError):
            logger.warning(
                "medstop_zip_lookup_failed",
                client_id=client.id,
                candidate_id=candidate.id,
                actor_id=current_user.id,
                category=exc.summary.category,
                detail=exc.summary.detail,
            )
        return medstop_error_response(exc, MedStopZipLookupResponse)

    logger.info(
        "medstop_zip_lookup_success",
        client_id=client.id,
        candidate_id=candidate.id,
        actor_id=current_user.id,
        zip=result.zip,
        city=result.city,
        state=result.state,
    )
    return MedStopZipLookupResponse(
        success=True,
        message=f"ZIP validated: {result.city}, {result.state}",
        zip=result.zip,
        city=result.city,
        state=result.state,
        country=result.country,
        latitude=result.latitude or None,
        longitude=result.longitude or None,
    )


@router.post(
    "/{candidate_id}/drug-test/medstop/register-applicant",
    response_model=MedStopRegisterApplicantResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="register_medstop_applicant",
    openapi_extra=agent_action(
        "order_drug_test",
        brief="Creates the candidate's applicant record in MedStop (needed before ordering a test); returns applicant_id. Orders no test. Check find_medstop_applicant first.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "lname": "Last name as on the CDL.",
            "fname": "First name as on the CDL.",
            "mname": "Middle name or initial; optional.",
            "birthdate": "Date of birth, ISO date YYYY-MM-DD.",
            "gender": "MALE or FEMALE (MedStop's two values).",
            "ssn": "Social Security number, digits; optional. Leave empty unless the user gives it; get_medstop_registration_prefill shows what is on file.",
            "address": "Street address line 1.",
            "address1": "Street address line 2 (apartment, suite); optional.",
            "zip": "ZIP or postal code; check it with validate_medstop_zip.",
            "city": "City.",
            "state": "Two-letter state code, e.g. TX.",
            "country": "Two-letter country code, default US.",
            "phone1": "Primary phone number with area code.",
            "email": "Email address; optional.",
            "emergencycontact": "Emergency contact name and phone, one line; optional.",
            "license": "CDL number exactly as printed.",
            "licensestate": "Two-letter code of the state that issued the CDL.",
            "licenseclass": "CDL class: A, B or C.",
            "licenseexpiration": "Expiration date of the CDL, ISO date YYYY-MM-DD. NOT the DOT medical card's expiry (medexpiration).",
            "medexpiration": "Expiration date of the DOT medical card, ISO date YYYY-MM-DD; optional.",
            "zip_validated": "True if the ZIP was checked with validate_medstop_zip. Default false.",
            "save_to_fleetmule": "True also saves these values onto the candidate's profile. False (default) only copies the CDL details back after MedStop accepts.",
        },
    ),
)
async def register_medstop_applicant(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    body: MedStopRegisterApplicantRequest,
) -> MedStopRegisterApplicantResponse:
    """Register a new MedStop applicant via the New Applicant wizard (Phase 3)."""
    from fleetmule_core.integrations.medstop.registration import (
        ApplicantRegistrationInput,
        validate_registration_input,
    )
    from fleetmule_core.services.medstop_service import register_applicant_for_candidate

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_session_cache_from_settings,
        parse_iso_date,
        parse_optional_iso_date,
    )

    ensure_medstop_is_selected(client)

    logger = structlog.get_logger()

    birthdate = parse_iso_date(body.birthdate, "birthdate")
    licenseexpiration = parse_iso_date(body.licenseexpiration, "licenseexpiration")

    form = ApplicantRegistrationInput(
        lname=body.lname,
        fname=body.fname,
        mname=body.mname or "",
        birthdate=birthdate,
        gender=body.gender,
        ssn=body.ssn or "",
        address=body.address,
        address1=body.address1 or "",
        zip=body.zip,
        city=body.city,
        state=body.state,
        country=body.country or "US",
        phone1=body.phone1,
        email=body.email or "",
        emergencycontact=body.emergencycontact or "",
        license=body.license,
        licensestate=body.licensestate,
        licenseclass=body.licenseclass,
        licenseexpiration=licenseexpiration,
        medexpiration=parse_optional_iso_date(body.medexpiration, "medexpiration"),
        zip_validated=body.zip_validated,
    )

    validation = validate_registration_input(form)
    if validation is not None:
        raise HTTPException(status_code=400, detail=validation.detail)

    result = await register_applicant_for_candidate(
        db,
        client.id,
        candidate,
        form,
        session_cache=medstop_session_cache_from_settings(settings),
        save_to_fleetmule=body.save_to_fleetmule,
        actor_id=current_user.id,
    )

    logger.info(
        "medstop_register_applicant_endpoint",
        client_id=client.id,
        candidate_id=candidate.id,
        actor_id=current_user.id,
        success=result.success,
        category=result.category,
        applicant_id=result.applicant_id,
    )
    return MedStopRegisterApplicantResponse(
        success=result.success,
        message=result.message,
        category=result.category,
        credential_source=result.credential_source,
        applicant_id=result.applicant_id,
        employee_id=result.employee_id,
        employee=result.employee,
    )


@router.post(
    "/{candidate_id}/drug-test/medstop/schedule-prefill",
    response_model=MedStopSchedulePrefillResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_medstop_schedule_prefill",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Returns defaults for MedStop's schedule sheet (phone, email, ZIP, SMS/email flags) for an applicant. Read-only despite POST. Booking: order_medstop_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "applicant_id": "MedStop's id for this applicant (not the Fleetmule candidate id); from find_medstop_applicant or register_medstop_applicant.",
            "employee": "Applicant display name to echo back as MedStop shows it; optional.",
        },
    ),
)
async def get_medstop_schedule_prefill(
    db: AsyncSessionDep,
    client: ClientDep,
    candidate: CandidateDep,
    body: MedStopSchedulePrefillRequest,
) -> MedStopSchedulePrefillResponse:
    """Defaults for the MedStop schedule sheet (phone/email/ZIP + applicant id)."""
    from fleetmule_core.services.medstop_service import build_schedule_prefill

    from src.api.medstop.helpers import ensure_medstop_is_selected

    ensure_medstop_is_selected(client)

    prefill = await build_schedule_prefill(
        db,
        candidate,
        applicant_id=body.applicant_id,
        employee_display=body.employee or "",
    )
    return MedStopSchedulePrefillResponse(
        applicant_id=prefill.applicant_id,
        employee_display=prefill.employee_display,
        phone=prefill.phone,
        email=prefill.email,
        default_zip=prefill.default_zip,
        sendsms="Y" if prefill.sendsms == "Y" else "N",
        sendemail="Y" if prefill.sendemail == "Y" else "N",
        missing_required=prefill.missing_required,
        field_gaps=[
            {
                "key": g.key,
                "label": g.label,
                "missing_on": g.missing_on,
            }
            for g in prefill.registration_gaps
        ],
    )


@router.post(
    "/{candidate_id}/drug-test/medstop/search-locations",
    response_model=MedStopLocationSearchResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="search_medstop_locations",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Finds MedStop collection sites near a ZIP for an applicant, optionally for a date. Read-only despite POST. Pick one with the user, then order_medstop_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "applicant_id": "MedStop's id for this applicant (not the Fleetmule candidate id); from find_medstop_applicant.",
            "zip": "ZIP code to search around, e.g. 75201.",
            "request_date": "Appointment date to check, ISO date YYYY-MM-DD; optional.",
        },
    ),
)
async def search_medstop_locations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    body: MedStopLocationSearchRequest,
) -> MedStopLocationSearchResponse:
    """Geocode ZIP and return nearby MedStop/FormFox testing locations."""
    from fleetmule_core.integrations.medstop.client import (
        MedStopApiError,
        MedStopLoginError,
    )
    from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError
    from fleetmule_core.services.medstop_service import search_locations_for_candidate

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_error_response,
        medstop_session_cache_from_settings,
        parse_optional_iso_date,
    )

    ensure_medstop_is_selected(client)

    logger = structlog.get_logger()
    request_date = parse_optional_iso_date(body.request_date, "request_date")

    try:
        geo, locations = await search_locations_for_candidate(
            db,
            client.id,
            applicant_id=body.applicant_id,
            zip_code=body.zip,
            request_date=request_date,
            session_cache=medstop_session_cache_from_settings(settings),
        )
    except (MedStopCredentialsError, MedStopLoginError, MedStopApiError) as exc:
        if isinstance(exc, MedStopApiError):
            logger.warning(
                "medstop_location_search_failed",
                client_id=client.id,
                candidate_id=candidate.id,
                actor_id=current_user.id,
                category=exc.summary.category,
                detail=exc.summary.detail,
            )
        return medstop_error_response(exc, MedStopLocationSearchResponse)

    return MedStopLocationSearchResponse(
        success=True,
        message=f"Found {len(locations)} location(s) near {geo.formatted_address}",
        formatted_address=geo.formatted_address,
        lat=geo.lat,
        lng=geo.lng,
        locations=[
            MedStopLocationItem(
                id=loc.id,
                name=loc.name,
                text=loc.text,
                address=loc.address,
                city=loc.city,
                state=loc.state,
                zip=loc.zip,
                pref=loc.pref,
                rating=loc.rating,
                requests=loc.requests,
            )
            for loc in locations
        ],
    )


@router.get(
    "/{candidate_id}/drug-test/medstop/locations/{location_id}",
    response_model=MedStopLocationDetailResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_medstop_location_detail",
    openapi_extra=agent_brief(
        "Returns one MedStop collection site's address, phone and weekly hours, for choosing an appointment time. Read-only. Site ids come from search_medstop_locations.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "location_id": "MedStop collection site id from search_medstop_locations. Do not invent one.",
        },
    ),
)
async def get_medstop_location_detail(
    db: AsyncSessionDep,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    location_id: str,
) -> MedStopLocationDetailResponse:
    """Location detail + work hours for date/time selection."""
    from fleetmule_core.integrations.medstop.client import (
        MedStopApiError,
        MedStopLoginError,
    )
    from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError
    from fleetmule_core.integrations.medstop.timezone import (
        resolve_medstop_site_timezone,
    )
    from fleetmule_core.services.medstop_service import get_location_detail_for_carrier

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_error_response,
        medstop_session_cache_from_settings,
    )

    ensure_medstop_is_selected(client)

    try:
        detail = await get_location_detail_for_carrier(
            db,
            client.id,
            location_id,
            session_cache=medstop_session_cache_from_settings(settings),
        )
    except (MedStopCredentialsError, MedStopLoginError, MedStopApiError) as exc:
        return medstop_error_response(exc, MedStopLocationDetailResponse)

    return MedStopLocationDetailResponse(
        success=True,
        message=detail.name or "Location loaded",
        id=detail.id,
        name=detail.name,
        address=detail.address,
        city=detail.city,
        state=detail.state,
        zip=detail.zip,
        phone=detail.phone,
        hours_html=detail.hours_html,
        hours=[
            MedStopLocationHoursRow(daynum=h.daynum, day=h.day, hours=h.hours)
            for h in detail.hours
        ],
        company=detail.company,
        timezone=resolve_medstop_site_timezone(state=detail.state, zip=detail.zip),
        lat=detail.lat or None,
        lng=detail.lng or None,
    )


async def _create_medstop_test_request_impl(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    body: MedStopCreateTestRequestBody,
) -> MedStopCreateTestRequestResponse:
    """Shared MedStop order implementation for canonical and legacy routes."""
    from fleetmule_core.integrations.medstop.driver_sync import (
        sync_schedule_contacts_to_driver,
    )
    from fleetmule_core.integrations.medstop.test_request import (
        TestRequestScheduleInput,
    )
    from fleetmule_core.services.medstop_service import (
        create_test_request_for_candidate,
    )

    from src.api.medstop.helpers import (
        ensure_medstop_is_selected,
        medstop_session_cache_from_settings,
        parse_iso_date,
    )

    ensure_medstop_is_selected(client)

    logger = structlog.get_logger()

    schedule = TestRequestScheduleInput(
        applicant_id=body.applicant_id,
        location_id=body.location_id,
        request_date=parse_iso_date(body.request_date, "request_date"),
        request_time=body.request_time,
        search_zip=body.search_zip,
        loc=body.loc or "",
        employee_display=body.employee_display or "",
        sendsms=body.sendsms,
        tosms=body.tosms or "",
        sendemail=body.sendemail,
        toemail=body.toemail or "",
        location_state=body.location_state or "",
        location_zip=body.location_zip or "",
    )

    if body.save_to_fleetmule:
        await sync_schedule_contacts_to_driver(
            db,
            candidate,
            phone=body.tosms or None,
            email=body.toemail or None,
            zip_code=body.search_zip or None,
            actor_id=current_user.id,
        )

    actor_name = user_display_name(current_user)
    result = await create_test_request_for_candidate(
        db,
        client.id,
        candidate,
        schedule,
        session_cache=medstop_session_cache_from_settings(settings),
        actor_name=actor_name or None,
        actor_id=str(current_user.id) if current_user.id is not None else None,
        use_payment_card=body.use_payment_card,
        billing_address_id=body.billing_address_id or "",
    )

    logger.info(
        "medstop_create_test_request_endpoint",
        client_id=client.id,
        candidate_id=candidate.id,
        actor_id=current_user.id,
        success=result.success,
        category=result.category,
        request_id=result.request_id,
        payment_mode=result.payment_mode,
        use_payment_card=body.use_payment_card,
    )
    return MedStopCreateTestRequestResponse(
        success=result.success,
        message=result.message,
        category=result.category,
        credential_source=result.credential_source,
        request_id=result.request_id,
        reference_id=result.reference_id,
        location_name=result.location_name,
        location_id=result.location_id,
        request_date=result.request_date,
        request_time=result.request_time,
        drugpanel=result.drugpanel,
        tamount=result.tamount,
        payment_mode=result.payment_mode,
        creditok=result.creditok,
        creditamount=result.creditamount,
        creditrequest=result.creditrequest,
        employer_id=result.employer_id,
        default_address_id=result.default_address_id,
        has_payment_card=result.has_payment_card,
        payment_card_label=result.payment_card_label,
        payment_card_last_four=result.payment_card_last_four,
        payment_card_holder=result.payment_card_holder,
        provider=result.provider,
        lab_reference_id=result.lab_reference_id,
        authorization_pdf_url=result.authorization_pdf_url,
    )


@router.post(
    "/{candidate_id}/drug-test/medstop/order",
    response_model=MedStopCreateTestRequestResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_medstop_drug_test",
    openapi_extra=agent_action(
        "order_drug_test",
        brief="Orders a PAID MedStop DOT drug test at a site; may notify the candidate. Ask first: name the cost and consent status; yes to order.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "applicant_id": "MedStop's id for this applicant (not the Fleetmule candidate id).",
            "location_id": "MedStop collection site id the user chose from the site search. Do not invent one.",
            "search_zip": "ZIP code the site search was run around.",
            "request_date": "Appointment date, as MedStop expects it (MM/DD/YYYY).",
            "request_time": "Appointment time, as MedStop expects it (e.g. 09:30 AM).",
            "billing_address_id": "MedStop billing address id; only needed when MedStop asks for card payment.",
            "employee_display": "Name shown to the site for the donor. Optional.",
            "loc": "Site label echoed back by the site search. Optional.",
            "location_state": "State of the chosen site. Optional.",
            "location_zip": "ZIP of the chosen site. Optional.",
            "save_to_fleetmule": "True files the order paperwork on the candidate's documents.",
            "sendemail": "Y has MedStop email the appointment details to toemail; N does not.",
            "sendsms": "Y has MedStop text the appointment details to tosms; N does not.",
            "toemail": "Email address MedStop should send to when sendemail is Y.",
            "tosms": "Phone number MedStop should text when sendsms is Y.",
            "use_payment_card": "True charges the stored card instead of prepaid credit. Only after a person agreed to the charge.",
        },
    ),
)
async def order_medstop_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    body: MedStopCreateTestRequestBody,
) -> MedStopCreateTestRequestResponse:
    """Order a MedStop DOT drug test (canonical provider-specific route).

    Requires carrier ``default_providers.drug_test`` to be ``medstop``.
    """
    return await _create_medstop_test_request_impl(
        db, current_user, client, candidate, settings, body
    )


@legacy_router.post(
    "/{candidate_id}/drug-test/medstop/create-test-request",
    response_model=MedStopCreateTestRequestResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="create_medstop_test_request",
)
async def create_medstop_test_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    body: MedStopCreateTestRequestBody,
) -> MedStopCreateTestRequestResponse:
    """Create a MedStop DOT drug-test request (legacy alias).

    Prefer ``POST .../drug-test/medstop/order``. Always uses MedStop
    ``payment=EMPLOYER`` (COMPANY MED-STOP CREDIT). While card payment is
    temporarily disabled (``MEDSTOP_CARD_PAYMENT_ENABLED=False``), insufficient
    prepaid credit returns ``insufficient_credit`` and fails the request. When
    card payment is re-enabled, ``creditok=N`` returns
    ``payment_confirmation_required``; retry with ``use_payment_card=true`` and
    a MedStop billing ``addressid``.
    """
    return await _create_medstop_test_request_impl(
        db, current_user, client, candidate, settings, body
    )


@router.get(
    "/{candidate_id}/drug-test/medstop/billing-addresses",
    response_model=MedStopBillingAddressListResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="list_medstop_billing_addresses",
    openapi_extra=agent_brief(
        "Lists the employer's saved MedStop billing addresses, needed only when MedStop asks for card payment. Read-only; order_medstop_drug_test uses the id.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "employer_id": "MedStop's own id for the carrier's employer account (not the Fleetmule carrier id).",
        },
    ),
)
async def list_medstop_billing_addresses(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    employer_id: str = Query(..., min_length=1),
) -> MedStopBillingAddressListResponse:
    """List MedStop saved billing addresses for the employer (ADDRESSBILLING)."""
    from fleetmule_core.integrations.medstop.client import (
        MedStopApiError,
        MedStopLoginError,
    )
    from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError
    from fleetmule_core.services.medstop_service import (
        list_billing_addresses_for_carrier,
    )

    from src.api.medstop.helpers import medstop_session_cache_from_settings

    logger = structlog.get_logger()
    try:
        addresses = await list_billing_addresses_for_carrier(
            db,
            client.id,
            employer_id,
            session_cache=medstop_session_cache_from_settings(settings),
        )
    except MedStopCredentialsError as exc:
        return MedStopBillingAddressListResponse(
            success=False,
            message=exc.summary.detail,
            category=exc.summary.category,
            employer_id=employer_id,
        )
    except (MedStopLoginError, MedStopApiError) as exc:
        return MedStopBillingAddressListResponse(
            success=False,
            message=exc.summary.detail,
            category=exc.summary.category,
            employer_id=employer_id,
        )

    logger.info(
        "medstop_billing_addresses_listed",
        client_id=client.id,
        candidate_id=candidate.id,
        employer_id=employer_id,
        count=len(addresses),
        actor_id=current_user.id,
    )
    return MedStopBillingAddressListResponse(
        success=True,
        message=f"Loaded {len(addresses)} billing address(es).",
        employer_id=employer_id,
        addresses=[
            MedStopBillingAddressItem(id=a.id, label=a.label, is_new=a.is_new)
            for a in addresses
        ],
    )


@router.get(
    "/{candidate_id}/drug-test/accusource/prefill",
    response_model=AccuSourceDrugPrefillResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_accusource_drug_prefill",
    openapi_extra=agent_brief(
        "Returns AccuSource drug-test order-form defaults and what is missing. Read-only; needs AccuSource as drug-test provider. Order: order_accusource_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_accusource_drug_prefill(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Return AccuSource full-profile drug order form defaults for a candidate.

    Requires carrier ``default_providers.drug_test`` to be ``accusource``.
    """
    from fleetmule_core.services.accusource_drug_service import (
        build_accusource_drug_prefill,
    )
    from fleetmule_core.services.provider_defaults import require_drug_test_provider

    try:
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="accusource",
        )
        prefill = await build_accusource_drug_prefill(db, candidate)
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    from dataclasses import asdict

    data = asdict(prefill)
    return AccuSourceDrugPrefillResponse(**data)


@router.post(
    "/{candidate_id}/drug-test/accusource/order",
    response_model=AccuSourceDrugOrderResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_accusource_drug_test",
    openapi_extra=agent_action(
        "order_drug_test",
        brief="Orders a PAID AccuSource drug screen; may notify the candidate. Only when the user names it. Ask first: name the cost and consent status; order only on a yes.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "AccuSource drug-screen order values (identity, address, reason, testing authority); all optional. get_accusource_drug_prefill returns what the candidate record supplies.",
        },
    ),
)
async def order_accusource_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: AccuSourceDrugOrderBody | None = Body(default=None),
) -> Any:
    """Order an AccuSource SourceDirect V2 drug screen for a candidate.

    Requires carrier ``default_providers.drug_test`` to be ``accusource``.
    Optional body supplies full-profile subject/order overrides from the
    AccuSource prefill form.

    Returns the updated candidate plus the AccuSource create-profile
    request/response (SSN redacted).
    """
    from datetime import date as date_cls

    from fleetmule_core.services.accusource_drug_service import (
        AccuSourceDrugOrderOptions,
    )

    options = None
    save_to_fleetmule = False
    if body is not None:
        save_to_fleetmule = bool(body.save_to_fleetmule)
        dob = None
        if body.dob:
            try:
                dob = date_cls.fromisoformat(body.dob.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="dob must be YYYY-MM-DD",
                ) from exc
        options = AccuSourceDrugOrderOptions(
            first_name=body.first_name,
            middle_name=body.middle_name,
            no_middle_flag=body.no_middle_flag,
            last_name=body.last_name,
            suffix=body.suffix,
            dob=dob,
            ssn=body.ssn,
            no_ssn_flag=body.no_ssn_flag,
            identification_country=body.identification_country,
            country_identification_number=body.country_identification_number,
            gender=body.gender,
            mothers_maiden_name=body.mothers_maiden_name,
            email=body.email,
            daytime_phone=body.daytime_phone,
            evening_phone=body.evening_phone,
            street_address=body.street_address,
            city=body.city,
            state=body.state,
            zip_postal=body.zip_postal,
            drug_zip=body.drug_zip,
            job_position=body.job_position,
            ecoc_email=body.ecoc_email,
            drug_screen_reason=body.drug_screen_reason,
            dot=body.dot,
            testing_authority=body.testing_authority,
            drug_screen_automatic_scheduling=body.drug_screen_automatic_scheduling,
            drug_screen_applicant_scheduling=body.drug_screen_applicant_scheduling,
        )
    try:
        result = await hiring_service.order_accusource_drug_test(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            options=options,
            save_to_fleetmule=save_to_fleetmule,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    notes = result.drug_test_notes or {}
    extras = getattr(result, "_accusource_order_extras", None) or {}
    return AccuSourceDrugOrderResponse(
        candidate=result,
        accusource_request=extras.get("accusource_request")
        or notes.get("accusource_request")
        or {},
        accusource_response=extras.get("accusource_response")
        if "accusource_response" in extras
        else notes.get("accusource_response"),
        mvr_service_id=extras.get("mvr_service_id", notes.get("mvr_service_id")),
        drug_service_id=extras.get("drug_service_id", notes.get("drug_service_id")),
        accounting_code=extras.get("accounting_code", notes.get("accounting_code")),
        accounting_code_id=extras.get(
            "accounting_code_id", notes.get("accounting_code_id")
        ),
    )


@router.get(
    "/{candidate_id}/drug-test/quest/prefill",
    response_model=QuestDrugPrefillResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_quest_drug_prefill",
    openapi_extra=agent_brief(
        "Returns Quest drug-test order-form defaults for the candidate and what is missing. Read-only; needs Quest as drug-test provider. Order: order_quest_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_quest_drug_prefill(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Return Quest ESP admin order form defaults for a candidate."""
    from dataclasses import asdict

    from fleetmule_core.services.provider_defaults import require_drug_test_provider
    from fleetmule_core.services.quest_drug_service import build_quest_drug_prefill

    try:
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="quest",
        )
        prefill = await build_quest_drug_prefill(db, candidate)
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    return QuestDrugPrefillResponse(**asdict(prefill))


@router.post(
    "/{candidate_id}/drug-test/quest/order",
    response_model=QuestDrugOrderResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_quest_drug_test",
    openapi_extra=agent_action(
        "order_drug_test",
        brief="Creates a PAID Quest drug-test order. Only when the user names Quest. Ask first: name the cost and consent status; order only on a yes.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Quest order values (identity, collection_site_id, DOT or non-DOT, observation); all optional. get_quest_drug_prefill returns what the candidate record supplies.",
        },
    ),
)
async def order_quest_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: QuestDrugOrderBody | None = Body(default=None),
) -> Any:
    """Create a Quest ESP drug order (collection site selected on the order form)."""
    from datetime import date as date_cls
    from datetime import datetime as datetime_cls

    from fleetmule_core.services.quest_drug_service import QuestDrugOrderOptions

    options = None
    save_to_fleetmule = False
    if body is not None:
        save_to_fleetmule = bool(body.save_to_fleetmule)
        dob = None
        if body.dob:
            try:
                dob = date_cls.fromisoformat(body.dob.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="dob must be YYYY-MM-DD",
                ) from exc
        end_dt = None
        if body.end_datetime:
            try:
                # Prefer wall-clock (no TZ) so EndDateTimeTimeZoneID applies correctly.
                raw_end = body.end_datetime.strip().replace("Z", "")
                # Drop offset if present (+00:00 / -05:00)
                if "+" in raw_end[10:] or raw_end.count("-") > 2:
                    # Keep date+time only before offset
                    for sep in ("+", "-"):
                        idx = raw_end.find(sep, 10)
                        if idx > 0:
                            raw_end = raw_end[:idx]
                            break
                end_dt = datetime_cls.fromisoformat(raw_end)
                if end_dt.tzinfo is not None:
                    end_dt = end_dt.replace(tzinfo=None)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="end_datetime must be ISO-8601 (YYYY-MM-DDTHH:MM)",
                ) from exc
        tz_id = (body.end_datetime_timezone_id or "").strip() or None
        if tz_id is not None and tz_id not in {str(i) for i in range(1, 9)}:
            raise HTTPException(
                status_code=400,
                detail="end_datetime_timezone_id must be 1–8 (Quest ESP §4.17)",
            )
        from fleetmule_core.integrations.quest_esp.constants import (
            QUEST_TESTING_AUTHORITIES,
        )

        authority = (body.testing_authority or "").strip().upper() or None
        if (
            body.is_dot is not False
            and authority
            and authority not in QUEST_TESTING_AUTHORITIES
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "testing_authority must be one of: "
                    + ", ".join(QUEST_TESTING_AUTHORITIES)
                ),
            )
        options = QuestDrugOrderOptions(
            first_name=body.first_name,
            middle_name=body.middle_name,
            last_name=body.last_name,
            dob=dob,
            primary_id=body.primary_id,
            phone=body.phone,
            email=body.email,
            is_dot=body.is_dot,
            testing_authority=authority,
            unit_codes=body.unit_codes,
            collection_site_id=body.collection_site_id,
            end_datetime=end_dt,
            end_datetime_timezone_id=tz_id,
            observation=body.observation,
            email_authorization_addresses=body.email_authorization_addresses,
        )
    try:
        result = await hiring_service.order_quest_drug_test(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            options=options,
            save_to_fleetmule=save_to_fleetmule,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    notes = result.drug_test_notes or {}
    return QuestDrugOrderResponse(
        candidate=result,
        quest_order_id=notes.get("quest_order_id"),
        reference_test_id=notes.get("reference_test_id"),
    )


@router.get(
    "/{candidate_id}/drug-test/i3screen/prefill",
    response_model=I3ScreenDrugPrefillResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_i3screen_drug_prefill",
    openapi_extra=agent_brief(
        "Returns i3screen drug-test order-form defaults and what is missing. Read-only; needs i3screen as drug-test provider. Order: order_i3screen_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_i3screen_drug_prefill(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Return i3screen admin order form defaults for a candidate."""
    from dataclasses import asdict

    from fleetmule_core.services.i3screen_drug_service import (
        build_i3screen_drug_prefill,
    )
    from fleetmule_core.services.provider_defaults import require_drug_test_provider

    try:
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="i3screen",
        )
        prefill = await build_i3screen_drug_prefill(db, candidate)
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    return I3ScreenDrugPrefillResponse(**asdict(prefill))


@router.post(
    "/{candidate_id}/drug-test/i3screen/order",
    response_model=I3ScreenDrugOrderResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="order_i3screen_drug_test",
    openapi_extra=agent_action(
        "order_drug_test",
        brief="Creates a PAID i3screen drug-test order. Only when user names it. Ask first: name the cost and consent status; yes to order. Site: schedule_i3screen_drug_test",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "i3screen order values (identity, address, package and location codes); all optional. get_i3screen_drug_prefill returns what the candidate record supplies.",
        },
    ),
)
async def order_i3screen_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: I3ScreenDrugOrderBody | None = Body(default=None),
) -> Any:
    """Create an i3screen drug order. Values are normalized to the Ordering API spec."""
    from datetime import date as date_cls
    from datetime import datetime as datetime_cls

    from fleetmule_core.services.i3screen_drug_service import I3ScreenDrugOrderOptions

    options = I3ScreenDrugOrderOptions()
    save_to_fleetmule = False
    if body is not None:
        save_to_fleetmule = bool(body.save_to_fleetmule)
        dob = None
        if body.dob:
            try:
                dob = date_cls.fromisoformat(body.dob.strip()[:10])
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="dob must be YYYY-MM-DD",
                ) from exc
        end_dt: datetime_cls | str | None = None
        if body.expiration_date_time:
            end_dt = body.expiration_date_time.strip()
        options = I3ScreenDrugOrderOptions(
            org_id=body.org_id,
            location_code=body.location_code,
            package_code=body.package_code,
            first_name=body.first_name,
            last_name=body.last_name,
            license_state=body.license_state,
            license_number=body.license_number,
            dob=dob,
            phone=body.phone,
            email=body.email,
            address=body.address,
            city=body.city,
            region=body.region,
            postal_code=body.postal_code,
            order_reason=body.order_reason,
            expiration=end_dt,
            dot_agency=body.dot_agency,
            report_message=body.report_message,
            lab_location_code=body.lab_location_code,
            observed_collection=body.observed_collection,
            scheduling_mode=(body.scheduling_mode or "participant").strip(),
        )
    try:
        result = await hiring_service.order_i3screen_drug_test(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            options=options,
            save_to_fleetmule=save_to_fleetmule,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    notes = result.drug_test_notes or {}
    cases = notes.get("cases") if isinstance(notes.get("cases"), list) else []
    return I3ScreenDrugOrderResponse(
        candidate=result,
        case_number=notes.get("case_number"),
        cases=[str(c) for c in cases],
        scheduling_url=notes.get("scheduling_url"),
        expiration=notes.get("expiration"),
        order_reference_number=notes.get("order_reference_number"),
    )


def _i3screen_site_item(site: Any) -> I3ScreenSiteItem:
    return I3ScreenSiteItem(
        collection_site_link_id=site.collection_site_link_id,
        collection_site_id=site.collection_site_id,
        name=site.name,
        address=site.address,
        address2=site.address2,
        city=site.city,
        state=site.state,
        postal_code=site.postal_code,
        phone=site.phone,
        latitude=site.latitude,
        longitude=site.longitude,
        distance_miles=site.distance_miles,
        resulting_vendor_name=site.resulting_vendor_name,
        collection_type_name=site.collection_type_name,
        is_electronic_ordering=site.is_electronic_ordering,
        dot_collection=site.dot_collection,
        contract_price=site.contract_price,
        hours=[
            I3ScreenSiteHoursItem(
                day=h.day,
                opens=h.opens,
                closes=h.closes,
                closed_for_lunch=h.closed_for_lunch,
                open_24_hours=h.open_24_hours,
            )
            for h in site.hours
        ],
    )


@router.post(
    "/{candidate_id}/drug-test/i3screen/collection-sites",
    response_model=I3ScreenSiteListResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="list_i3screen_collection_sites",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Searches i3screen collection sites near the candidate (or a given ZIP) for their open case. Read-only despite POST. Book one: schedule_i3screen_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "body": "Optional filters: {postal_code, search_radius in miles (snaps to 5, 10, 15, 20, 25, 30, 40, 50 or 100; default 25), address, municipality, province (two-letter state), show_price (bool, default true)}. Blank falls back to the candidate's address, then the carrier's. An explicit ZIP searches by ZIP only unless address and municipality are also sent.",
        },
    ),
)
async def list_i3screen_collection_sites(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: I3ScreenSiteSearchBody | None = Body(default=None),
) -> Any:
    """Search i3screen collection sites for this candidate's open case.

    POST rather than GET because the search carries a full street address, and
    it mirrors i3screen's own verb. Blank filters fall back to the candidate's
    address, then the carrier's.
    """
    from fleetmule_core.integrations.i3screen.scheduling import (
        normalize_search_radius,
    )
    from fleetmule_core.services.i3screen_scheduling_service import (
        list_i3screen_collection_sites as _list_sites,
    )
    from fleetmule_core.services.i3screen_scheduling_service import (
        resolve_case_number,
    )

    filters = body or I3ScreenSiteSearchBody()
    try:
        case_number = resolve_case_number(candidate)
        result = await _list_sites(
            db,
            client_id=client.id,
            candidate=candidate,
            postal_code=filters.postal_code,
            search_radius=filters.search_radius,
            address=filters.address,
            municipality=filters.municipality,
            province=filters.province,
            show_price=filters.show_price,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    return I3ScreenSiteListResponse(
        success=result.success,
        message=result.message,
        reason=result.reason,
        case_number=case_number,
        search_radius=normalize_search_radius(filters.search_radius),
        sites=[_i3screen_site_item(s) for s in result.sites],
    )


@router.post(
    "/{candidate_id}/drug-test/i3screen/schedule",
    response_model=I3ScreenScheduleResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="schedule_i3screen_drug_test",
    openapi_extra=agent_action(
        "order_drug_test",
        brief="Books the PAID i3screen test at a chosen site; may notify the candidate. After order_i3screen_drug_test. Ask first: name cost and consent status; yes to book.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "collection_site_link_id": "Id of the collection site the user picked, from the i3screen site search. Do not invent one.",
            "site": "Details of the chosen site as the site search returned them. Optional.",
        },
    ),
)
async def schedule_i3screen_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: I3ScreenScheduleBody = Body(...),
) -> Any:
    """Book the candidate's i3screen case at the chosen collection site.

    Takes ``collection_site_link_id`` from the site search — the site/vendor
    pairing, not the site id. The picked row is echoed back in ``site`` so the
    booking can be displayed without re-querying a case that is no longer
    schedulable.
    """
    from fleetmule_core.integrations.i3screen.scheduling import (
        I3ScreenSite,
        I3ScreenSiteHours,
    )
    from fleetmule_core.services.i3screen_scheduling_service import (
        resolve_case_number,
    )
    from fleetmule_core.services.i3screen_scheduling_service import (
        schedule_i3screen_drug_test as _schedule,
    )

    picked = None
    if body.site is not None:
        picked = I3ScreenSite(
            collection_site_link_id=body.site.collection_site_link_id,
            collection_site_id=body.site.collection_site_id,
            name=body.site.name,
            address=body.site.address,
            address2=body.site.address2,
            city=body.site.city,
            state=body.site.state,
            postal_code=body.site.postal_code,
            phone=body.site.phone,
            latitude=body.site.latitude,
            longitude=body.site.longitude,
            distance_miles=body.site.distance_miles,
            resulting_vendor_name=body.site.resulting_vendor_name,
            collection_type_name=body.site.collection_type_name,
            is_electronic_ordering=body.site.is_electronic_ordering,
            dot_collection=body.site.dot_collection,
            contract_price=body.site.contract_price,
            hours=[
                I3ScreenSiteHours(
                    day=h.day,
                    opens=h.opens,
                    closes=h.closes,
                    closed_for_lunch=h.closed_for_lunch,
                    open_24_hours=h.open_24_hours,
                )
                for h in body.site.hours
            ],
        )

    try:
        case_number = resolve_case_number(candidate)
        result = await _schedule(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            collection_site_link_id=body.collection_site_link_id,
            site=picked,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    return I3ScreenScheduleResponse(
        candidate=result,
        case_number=case_number,
        collection_site_link_id=body.collection_site_link_id,
    )


@router.post(
    "/{candidate_id}/drug-test/quest/ui-url",
    response_model=QuestUiUrlResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_quest_drug_ui_url",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Returns a short-lived Quest page URL to view or edit the candidate's open Quest order, only while Ordered or Scheduled. Read-only; hand the link over promptly.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_quest_drug_ui_url(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Return a short-lived Quest DisplayURL (open immediately in the browser).

    Allowed when Settings ``drug_test`` is ``quest``, or when this candidate
    already has an in-flight Quest order (``drug_test_notes.provider``).
    """
    from fleetmule_core.integrations.quest_esp import QuestEspError
    from fleetmule_core.integrations.quest_esp.credentials import (
        QuestEspCredentialsError,
        build_quest_esp_client_for_carrier,
    )
    from fleetmule_core.services.provider_defaults import require_drug_test_provider

    notes = candidate.drug_test_notes or {}
    try:
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="quest",
            ordered_provider=notes.get("provider"),
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    if notes.get("provider") and notes.get("provider") != "quest":
        raise HTTPException(status_code=400, detail="Candidate drug order is not Quest")
    quest_order_id = (notes.get("quest_order_id") or "").strip() or None
    reference_test_id = (notes.get("reference_test_id") or "").strip() or None
    if not quest_order_id and not reference_test_id:
        raise HTTPException(
            status_code=400,
            detail="No Quest order on this candidate — order a drug test first",
        )

    # ESP §2.2 — DisplayURL only while Ordered / Scheduled.
    from fleetmule_core.integrations.quest_esp.status import is_quest_order_editable

    if not is_quest_order_editable(
        quest_status=notes.get("quest_status"),
        quest_result_id=notes.get("quest_result_id"),
        drug_test_status=getattr(candidate, "drug_test_status", None),
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Quest order can only be updated while Ordered or Scheduled "
                "(before a result is received)"
            ),
        )

    try:
        client_esp = await build_quest_esp_client_for_carrier(db, client.id)
    except QuestEspCredentialsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        resp = await client_esp.get_order_details(
            quest_order_id=quest_order_id,
            reference_test_id=reference_test_id,
        )
    except QuestEspError as exc:
        logger.warning("quest_esp_request_failed", exc_info=True)
        raise HTTPException(
            status_code=502, detail="The Quest service returned an error"
        ) from exc

    display_url = (resp.parsed.get("DisplayURL") or "").strip()
    if not display_url:
        raise HTTPException(
            status_code=502,
            detail="Quest GetOrderDetails did not return a DisplayURL",
        )
    return QuestUiUrlResponse(
        display_url=display_url,
        quest_order_id=quest_order_id or resp.parsed.get("QuestOrderID"),
        reference_test_id=reference_test_id or resp.parsed.get("ReferenceTestID"),
    )


@router.get(
    "/{candidate_id}/drug-test/quest/documents/{doc_type}",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="get_quest_drug_document",
)
async def get_quest_drug_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    doc_type: str,
) -> Any:
    """Stream a Quest document (e.g. QPassport) via GetDocument."""
    from fastapi.responses import Response
    from fleetmule_core.integrations.quest_esp import QuestEspError
    from fleetmule_core.integrations.quest_esp.constants import QUEST_DOC_TYPES
    from fleetmule_core.integrations.quest_esp.credentials import (
        QuestEspCredentialsError,
        build_quest_esp_client_for_carrier,
    )
    from fleetmule_core.services.provider_defaults import require_drug_test_provider

    notes = candidate.drug_test_notes or {}
    try:
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="quest",
            ordered_provider=notes.get("provider"),
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    if doc_type not in QUEST_DOC_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported document type. Allowed: {sorted(QUEST_DOC_TYPES)}",
        )

    quest_order_id = (notes.get("quest_order_id") or "").strip() or None
    reference_test_id = (notes.get("reference_test_id") or "").strip() or None
    if not quest_order_id and not reference_test_id:
        raise HTTPException(status_code=400, detail="No Quest order on this candidate")

    try:
        esp = await build_quest_esp_client_for_carrier(db, client.id)
        data = await esp.get_document(
            document_type=doc_type,
            quest_order_id=quest_order_id,
            reference_test_id=reference_test_id,
        )
    except QuestEspCredentialsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QuestEspError as exc:
        logger.warning("quest_esp_request_failed", exc_info=True)
        raise HTTPException(
            status_code=502,
            detail="Document is not available",
        ) from exc

    media = "application/pdf" if data[:4] == b"%PDF" else "application/octet-stream"
    return Response(
        content=data,
        media_type=media,
        headers={
            "Content-Disposition": f'attachment; filename="quest_{doc_type}_{candidate.id}.pdf"'
        },
    )


@router.post(
    "/{candidate_id}/drug-test/quest/cancel",
    response_model=QuestDrugOrderResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="cancel_quest_drug_test",
    openapi_extra=agent_action(
        "other",
        brief="Cancels a Quest drug-test order while it is Ordered or Scheduled. Not for other providers. Confirm with the user first.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def cancel_quest_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Cancel a Quest order while Ordered/Scheduled (CancelOrder SOAP)."""
    from fleetmule_core.integrations.quest_esp import QuestEspError
    from fleetmule_core.integrations.quest_esp.credentials import (
        QuestEspCredentialsError,
        build_quest_esp_client_for_carrier,
    )
    from fleetmule_core.services.provider_defaults import require_drug_test_provider

    notes = dict(candidate.drug_test_notes or {})
    try:
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="quest",
            ordered_provider=notes.get("provider"),
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    quest_order_id = (notes.get("quest_order_id") or "").strip() or None
    reference_test_id = (notes.get("reference_test_id") or "").strip() or None
    if not quest_order_id and not reference_test_id:
        raise HTTPException(status_code=400, detail="No Quest order to cancel")

    from fleetmule_core.integrations.quest_esp.status import is_quest_order_editable

    if not is_quest_order_editable(
        quest_status=notes.get("quest_status"),
        quest_result_id=notes.get("quest_result_id"),
        drug_test_status=getattr(candidate, "drug_test_status", None),
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Quest order can only be cancelled while Ordered or Scheduled "
                "(before a result is received)"
            ),
        )

    try:
        esp = await build_quest_esp_client_for_carrier(db, client.id)
        await esp.cancel_order(
            quest_order_id=quest_order_id,
            reference_test_id=reference_test_id,
        )
    except QuestEspCredentialsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QuestEspError as exc:
        logger.warning("quest_esp_request_failed", exc_info=True)
        raise HTTPException(
            status_code=502, detail="The Quest service returned an error"
        ) from exc

    notes["quest_status"] = "CANCELLED"
    notes["terminal_no_result"] = True
    candidate.drug_test_notes = notes
    candidate.drug_test_status = None
    await candidate.save(db)
    return QuestDrugOrderResponse(
        candidate=candidate,
        quest_order_id=quest_order_id,
        reference_test_id=reference_test_id,
    )


@router.get(
    "/{candidate_id}/drug-test/quest/collection-sites",
    response_model=QuestCollectionSiteListResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="list_quest_collection_sites",
    openapi_extra=agent_brief(
        "Lists cached Quest collection sites (DOT by default) filtered by state, ZIP or text, for picking a site. Read-only. Order: order_quest_drug_test.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "is_dot": "True (default) lists sites that do DOT collections; false lists non-DOT (SAP) sites.",
            "state": "Two-letter state code to filter by, e.g. TX.",
            "q": "Free text matched against site name, city, state, site code, address and ZIP.",
            "postal_code": "ZIP or ZIP+4 to narrow to (matches by digit prefix).",
            "limit": "Maximum sites returned (default 50, capped at 200).",
        },
    ),
)
async def list_quest_collection_sites(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    is_dot: bool = True,
    state: str | None = Query(None, max_length=64),
    q: str | None = Query(None, max_length=200),
    postal_code: str | None = Query(None, max_length=20),
    limit: int = 50,
) -> Any:
    """List cached Quest collection sites for the admin site picker.

    Filters ``IsActive`` and NIDA (DOT) vs SAP (non-DOT) per plan.
    ``q`` matches name, city, state, site code, address, and ZIP.
    ``postal_code`` narrows to ZIP / ZIP+4 (digit-prefix match).
    """
    import re

    from fleetmule_core.models.quest import QuestCollectionSite
    from fleetmule_core.services.provider_defaults import require_drug_test_provider
    from sqlalchemy import func, or_
    from sqlmodel import select

    try:
        notes = candidate.drug_test_notes or {}
        require_drug_test_provider(
            getattr(client, "settings", None),
            expected="quest",
            ordered_provider=notes.get("provider"),
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    stmt = select(QuestCollectionSite).where(QuestCollectionSite.is_active.is_(True))
    if is_dot:
        stmt = stmt.where(QuestCollectionSite.nida_collections.is_(True))
    else:
        stmt = stmt.where(QuestCollectionSite.sap_collections.is_(True))
    if state:
        stmt = stmt.where(QuestCollectionSite.state == state.strip().upper())

    def _zip_digits(raw: str) -> str:
        return re.sub(r"\D", "", raw or "")

    def _looks_like_zip(raw: str) -> bool:
        """True when the query is primarily a ZIP / ZIP+4."""
        digits = _zip_digits(raw)
        if len(digits) < 3:
            return False
        compact = re.sub(r"[\s\-]", "", raw or "")
        return bool(compact) and len(digits) >= max(3, int(len(compact) * 0.7))

    def _postal_match_clauses(zip_raw: str):
        """Match stored ZIP / ZIP+4 even when punctuation differs."""
        digits = _zip_digits(zip_raw)
        if len(digits) < 3:
            return []
        prefix = digits[:5]
        postal_digits = func.regexp_replace(
            func.coalesce(QuestCollectionSite.postal_code, ""),
            r"[^0-9]",
            "",
            "g",
        )
        return [
            QuestCollectionSite.postal_code.ilike(f"{prefix}%"),  # type: ignore[union-attr]
            QuestCollectionSite.postal_code.ilike(f"%{prefix}%"),  # type: ignore[union-attr]
            postal_digits.like(f"{digits}%"),
            postal_digits.like(f"{prefix}%"),
        ]

    zip_filter = (postal_code or "").strip()
    if zip_filter:
        zip_clauses = _postal_match_clauses(zip_filter)
        if zip_clauses:
            stmt = stmt.where(or_(*zip_clauses))
        else:
            like = f"%{zip_filter}%"
            stmt = stmt.where(QuestCollectionSite.postal_code.ilike(like))  # type: ignore[union-attr]

    text_q = (q or "").strip()
    zip_like_q = _looks_like_zip(text_q) if text_q else False
    if text_q:
        like = f"%{text_q}%"
        clauses = [
            QuestCollectionSite.name.ilike(like),  # type: ignore[union-attr]
            QuestCollectionSite.city.ilike(like),  # type: ignore[union-attr]
            QuestCollectionSite.state.ilike(like),  # type: ignore[union-attr]
            QuestCollectionSite.site_code.ilike(like),  # type: ignore[union-attr]
            QuestCollectionSite.address1.ilike(like),  # type: ignore[union-attr]
            QuestCollectionSite.postal_code.ilike(like),  # type: ignore[union-attr]
        ]
        if zip_like_q:
            clauses.extend(_postal_match_clauses(text_q))
        stmt = stmt.where(or_(*clauses))

    order_cols = [QuestCollectionSite.city, QuestCollectionSite.name]
    # Prefer ZIP-prefix hits when the operator typed a ZIP-like query.
    if zip_filter or zip_like_q:
        digits = _zip_digits(zip_filter or text_q)
        prefix = digits[:5] if digits else ""
        if prefix:
            order_cols.insert(
                0,
                QuestCollectionSite.postal_code.ilike(f"{prefix}%").desc(),  # type: ignore[union-attr]
            )
    stmt = stmt.order_by(*order_cols).limit(min(max(limit, 1), 200))
    rows = list((await db.execute(stmt)).scalars().all())
    return QuestCollectionSiteListResponse(
        sites=[
            QuestCollectionSiteItem(
                site_code=r.site_code,
                name=r.name,
                address1=r.address1,
                city=r.city,
                state=r.state,
                postal_code=r.postal_code,
                phone=r.phone,
                nida_collections=r.nida_collections,
                sap_collections=r.sap_collections,
                open_to_public=r.open_to_public,
                is_active=r.is_active,
                collection_site_type_id=r.collection_site_type_id,
            )
            for r in rows
        ]
    )


@router.post(
    "/{candidate_id}/drug-test/medstop/cancel-test-request",
    response_model=MedStopCancelTestRequestResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="cancel_medstop_test_request",
    openapi_extra=agent_action(
        "other",
        brief="Cancels a scheduled MedStop drug-test request. Not for other providers. Confirm with the user first.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "comment": "Why it is being cancelled; sent to MedStop. Optional.",
        },
    ),
)
async def cancel_medstop_test_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
    # Defaulted because every field is optional, so a bare call is a valid
    # one; required, a bare call was a 422 naming only the body.
    body: MedStopCancelTestRequestBody = MedStopCancelTestRequestBody(),
) -> MedStopCancelTestRequestResponse:
    """Cancel a scheduled MedStop drug-test request.

    Reads ``GET /request/<id>``, posts ``POST /request/status/wiz`` with
    MedStop's own employee/location/date, then reads the request back to
    confirm it is CANCELED. A request already cancelled in MedStop is only
    reset here.
    """
    from fleetmule_core.services.medstop_service import (
        cancel_test_request_for_candidate,
    )

    from src.api.medstop.helpers import medstop_session_cache_from_settings

    result = await cancel_test_request_for_candidate(
        db,
        client.id,
        candidate,
        comment=(body.comment or "").strip(),
        session_cache=medstop_session_cache_from_settings(settings),
        actor_name=user_display_name(current_user),
        actor_id=str(current_user.id) if current_user.id is not None else None,
    )
    logger.info(
        "medstop_cancel_test_request_endpoint",
        actor_id=current_user.id,
        candidate_id=candidate.id,
        client_id=client.id,
        success=result.success,
        category=result.category,
        request_id=result.request_id,
    )
    return MedStopCancelTestRequestResponse(
        success=result.success,
        message=result.message,
        category=result.category,
        credential_source=result.credential_source,
        request_id=result.request_id,
    )


@router.get(
    "/{candidate_id}/drug-test/medstop/tracking",
    response_model=MedStopTrackingResponse,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_medstop_test_tracking",
    openapi_extra=agent_brief(
        brief="Current status of this candidate's MedStop drug test: request state, collection details and result history. Read-only.",
        params={
            "candidate_id": "Id of the candidate whose drug test to check; find it with list_candidates.",
        },
    ),
)
async def get_medstop_test_tracking(
    db: AsyncSessionDep,
    client: ClientDep,
    candidate: CandidateDep,
    settings: SettingsDep,
) -> MedStopTrackingResponse:
    """Where the candidate's scheduled MedStop drug test stands.

    Reads the test request, its collected test and both status histories from
    MedStop. Changes nothing: recording the result stays a recruiter's call.
    """
    from fleetmule_core.services.medstop_service import (
        track_test_request_for_candidate,
    )

    from src.api.medstop.helpers import medstop_session_cache_from_settings

    result = await track_test_request_for_candidate(
        db,
        client.id,
        candidate,
        session_cache=medstop_session_cache_from_settings(settings),
    )
    snap = result.snapshot
    if snap is None:
        return MedStopTrackingResponse(
            success=False,
            message=result.message,
            category=result.category,
        )
    outcome = snap.outcome
    return MedStopTrackingResponse(
        success=True,
        message=result.message,
        checked_at=result.checked_at,
        request_id=snap.request_id,
        request_status=snap.request_status,
        stage=snap.stage,
        stage_label=snap.stage_label,
        stage_detail=snap.stage_detail,
        can_cancel=snap.can_cancel,
        location=snap.location,
        appointment_date=snap.appointment_date or None,
        appointment_time=snap.appointment_time or None,
        test_id=snap.test_id or None,
        test_status=snap.test_status or None,
        collected_date=snap.collected_date or None,
        collected_time=snap.collected_time or None,
        outcome=(
            MedStopTrackingOutcome(
                kind=outcome.kind,
                result=outcome.result,
                reason=outcome.reason,
                mro_remarks=outcome.mro_remarks,
                reviewed_date=outcome.reviewed_date or None,
                mro=outcome.mro,
                laboratory=outcome.laboratory,
                specimen_id=outcome.specimen_id,
            )
            if outcome
            else None
        ),
        steps=[
            MedStopTrackingStep(key=s.key, label=s.label, state=s.state, at=s.at)
            for s in snap.steps
        ],
        timeline=[
            MedStopTrackingEvent(
                at=e.at,
                source=e.source,
                status=e.status,
                title=e.title,
                detail=e.detail,
            )
            for e in snap.timeline
        ],
    )


def _has_accusource_drug_order(candidate) -> bool:
    notes = candidate.drug_test_notes or {}
    provider = str(notes.get("provider") or "").strip().lower()
    return provider == "accusource" and bool(notes.get("profile_id"))


_NO_ACCUSOURCE_DRUG_ORDER = "This candidate has no AccuSource drug test order."


@router.get(
    "/{candidate_id}/drug-test/accusource/tracking",
    response_model=AccuSourceTrackingResponse,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_accusource_drug_test_tracking",
    openapi_extra=agent_brief(
        brief="Where this candidate's AccuSource drug test stands: order status, collection, lab and MRO progress, and its history. Read-only.",
        params={
            "candidate_id": "Id of the candidate whose drug test to check; find it with list_candidates.",
        },
    ),
)
async def get_accusource_drug_test_tracking(
    candidate: CandidateDep,
) -> AccuSourceTrackingResponse:
    """Where the candidate's AccuSource drug test stands, as last reported.

    Built from what AccuSource has sent (order statuses, the drug vendor's
    collection, lab and MRO events, the report) and the hourly poll. Calls
    nothing; ``refresh_accusource_drug_test`` reads AccuSource now.
    """
    from src.services import accusource_drug_tracking as drug_tracking

    if not _has_accusource_drug_order(candidate):
        return AccuSourceTrackingResponse(
            success=False, message=_NO_ACCUSOURCE_DRUG_ORDER
        )
    return AccuSourceTrackingResponse(**drug_tracking.build_snapshot(candidate))


@router.post(
    "/{candidate_id}/drug-test/accusource/refresh",
    response_model=AccuSourceTrackingResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="refresh_accusource_drug_test",
    openapi_extra=agent_action(
        "update_driver",
        brief="Reads the AccuSource drug order's status now and saves it; attaches the report if the result is in. Orders nothing, costs nothing.",
        params={
            "candidate_id": "Id of the candidate whose drug test to refresh; find it with list_candidates.",
        },
    ),
)
async def refresh_accusource_drug_test(
    db: AsyncSessionDep,
    candidate: CandidateDep,
) -> AccuSourceTrackingResponse:
    """Read the AccuSource drug order now, and finish the test if it is done.

    The same step the webhooks and the hourly poll take, so a refresh can move
    the test to results ready (report attached) or record it as cancelled.
    When AccuSource cannot be read the answer is still 200, with
    ``refreshed=false``, a message, and the state as last known.
    """
    from fleetmule_core.integrations.accusource import (
        AccuSourceCredentialsError,
        build_accusource_client,
    )

    from src.services import accusource_drug_tracking as drug_tracking

    if not _has_accusource_drug_order(candidate):
        return AccuSourceTrackingResponse(
            success=False, message=_NO_ACCUSOURCE_DRUG_ORDER
        )

    pid = str(candidate.drug_test_notes["profile_id"])
    try:
        as_client = await build_accusource_client(db, candidate.client_id)
    except AccuSourceCredentialsError as exc:
        return AccuSourceTrackingResponse(
            **{
                **drug_tracking.build_snapshot(candidate),
                "refreshed": False,
                "message": str(exc),
            }
        )

    live = await drug_tracking.fetch_drug_orders(as_client, pid)
    await drug_tracking.reconcile(db, candidate, as_client, source="refresh", live=live)
    snapshot = drug_tracking.build_snapshot(candidate)
    snapshot["refreshed"] = live.error is None
    snapshot["message"] = live.error or ""
    return AccuSourceTrackingResponse(**snapshot)


@router.post(
    "/{candidate_id}/drug-test/schedule",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="schedule_drug_test",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records a drug-test appointment (link, clinic, date) and emails the candidate; marks the test scheduled. Orders nothing and bills nothing.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "scheduling_url": "Link the candidate uses to book or find the test. Required; ask the user, do not guess.",
            "clinic_name": "Name of the clinic. Optional.",
            "scheduled_date": "Appointment date as the user stated it, e.g. '2026-10-14'. Optional.",
        },
    ),
)
async def schedule_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: DrugTestScheduleRequest,
    background_tasks: BackgroundTasks,
) -> Any:
    """Send scheduling link and update drug test status to scheduled.

    Rejected when the carrier set ``default_providers.drug_test`` to ``disabled``.
    """
    from fleetmule_core.services.provider_defaults import require_drug_test_enabled

    try:
        require_drug_test_enabled(client.settings)
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    return await hiring_service.schedule_drug_test(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        client_name=client.name,
        scheduling_url=body.scheduling_url,
        clinic_name=body.clinic_name,
        scheduled_date=body.scheduled_date,
    )


@router.put(
    "/{candidate_id}/drug-test/result",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="record_drug_test_result",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records a drug-test outcome by hand: scheduled, passed, failed or cancelled (cancelled resets it for re-ordering). Passed may auto-advance. Orders nothing.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "result": "scheduled, passed, failed or cancelled. Only what the user says the lab or clinic reported; ordering is done by the provider tools.",
            "notes": "Optional free-text comment saved with the result.",
        },
    ),
)
async def record_drug_test_result(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: DrugTestResultRequest,
) -> Any:
    """Record drug test result (passed/failed/cancelled).

    Rejected when the carrier set ``default_providers.drug_test`` to ``disabled``.
    """
    from fleetmule_core.services.provider_defaults import require_drug_test_enabled

    try:
        require_drug_test_enabled(client.settings)
    except DomainValidationError as exc:
        _raise_domain_error(exc)

    return await hiring_service.record_drug_test_result(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        result=body.result,
        notes=body.notes,
    )


_PSP_ALREADY_RUN = (
    "PSP has already been run for this candidate and cannot be re-ordered."
)

# A claim on a PSP order (see run_psp) whose request never came back — the
# process died mid-call — stops blocking after this long. The provider call
# itself times out well inside it.
_PSP_CLAIM_STALE_AFTER = timedelta(minutes=5)
# The columns the claim writes.
_PSP_CLAIM_FIELDS = ["psp_ordered_at", "psp_status", "psp_order_id"]


def _psp_can_be_ordered(candidate: Driver, now: datetime) -> bool:
    """Whether a PSP may be ordered for *candidate* (mirrors :func:`_psp_orderable`).

    A PSP is ordered once. The exceptions are the cases where nothing was
    delivered: an order that came back as an error (not charged), and a claim
    left behind by a request that died before it reached the provider.
    """
    if candidate.psp_ordered_at is None or candidate.psp_status == "error":
        return True
    ordered_at = candidate.psp_ordered_at
    if ordered_at.tzinfo is None:
        ordered_at = ordered_at.replace(tzinfo=UTC)
    return (
        candidate.psp_status == "pending"
        and candidate.psp_order_id is None
        and ordered_at < now - _PSP_CLAIM_STALE_AFTER
    )


def _psp_orderable(now: datetime):
    """The same rule as :func:`_psp_can_be_ordered`, as a SQL condition."""
    return or_(
        Driver.psp_ordered_at.is_(None),
        Driver.psp_status == "error",
        and_(
            Driver.psp_status == "pending",
            Driver.psp_order_id.is_(None),
            Driver.psp_ordered_at < now - _PSP_CLAIM_STALE_AFTER,
        ),
    )


@router.post(
    "/{candidate_id}/run-psp",
    response_model=ScreeningRunResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="run_psp",
    openapi_extra=agent_action(
        "order_psp",
        brief="Orders a PAID PSP report (crash/inspection history). Ask first: name the cost and consent status; order only on a yes. Licence mismatch refused. Not an MVR.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def run_psp(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    confirm_license_number: ConfirmLicenseNumber = False,
) -> Any:
    """Initiate a PSP (Pre-Employment Screening Program) check.
    Refused with 409 ``license_mismatch`` when the license number ordered on
    differs from the CDL on file: show the user both numbers, and pass
    ``confirm_license_number=true`` only once they confirm that number is right.
    """
    await ensure_can_charge(db, client.id)
    if not _psp_can_be_ordered(candidate, datetime.now(UTC)):
        raise HTTPException(status_code=409, detail=_PSP_ALREADY_RUN)

    # The order below goes straight to the provider, past core's run_psp, so
    # the licence check that core runs for every MVR is asked for here.
    if _LICENSE_CHECK_IN_CORE:
        try:
            await _verify_license_against_cdl(
                db,
                candidate,
                purpose="PSP report",
                confirmed=confirm_license_number,
            )
        except _LICENSE_MISMATCH_ERRORS as exc:
            await _raise_license_mismatch(
                exc,
                db=db,
                candidate=candidate,
                actor=current_user,
                screening_type="psp",
            )

    from fleetmule_core.services.psp_service import get_psp_service
    from fleetmule_core.services.psp_service.pdf import build_psp_pdf
    from fleetmule_core.services.screening_report_service import attach_screening_report

    # Claim the order before the provider is called. The check above read the
    # candidate as this request loaded it; two requests a moment apart both pass
    # it, both order and both get charged. The claim is one conditional UPDATE,
    # so only one of them can make it.
    now = datetime.now(UTC)
    before = (candidate.psp_status, candidate.psp_ordered_at, candidate.psp_order_id)
    claim = await db.execute(
        update(Driver)
        .where(Driver.id == candidate.id, _psp_orderable(now))
        .values(psp_ordered_at=now, psp_status="pending", psp_order_id=None)
        .execution_options(synchronize_session=False)
    )
    await db.commit()
    if claim.rowcount != 1:
        raise HTTPException(status_code=409, detail=_PSP_ALREADY_RUN)
    # Re-read what the UPDATE wrote. Setting the attributes by hand would leave
    # the session believing the old values are still stored, and a later change
    # back to one of them (an error result clears psp_ordered_at) would not be
    # written.
    await db.refresh(candidate, attribute_names=_PSP_CLAIM_FIELDS)

    psp_svc = get_psp_service()
    try:
        order = await psp_svc.order_psp(candidate)
    except Exception as exc:
        # Nothing was ordered: give the claim back so the PSP can be tried
        # again, and leave the candidate as it was. (A request cancelled
        # mid-call cannot do this; its claim goes stale instead.)
        await db.execute(
            update(Driver)
            .where(Driver.id == candidate.id)
            .values(
                psp_status=before[0], psp_ordered_at=before[1], psp_order_id=before[2]
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        await db.refresh(candidate, attribute_names=_PSP_CLAIM_FIELDS)
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail=str(exc)) from None
        raise

    psp_provider = get_settings().psp_default_provider

    candidate.psp_provider = psp_provider
    candidate.psp_order_id = order.order_id
    candidate.psp_status = order.status
    candidate.psp_result = (
        "pass"
        if order.status == "clear"
        else ("review" if order.status == "review" else None)
    )
    # An error result is no report and no charge (see the debit below), so it
    # does not use up the candidate's one PSP: it can be ordered again.
    candidate.psp_ordered_at = None if order.status == "error" else now
    # PSP is synchronous — completed immediately
    candidate.psp_completed_at = (
        now if order.status not in ("pending", "error") else None
    )
    if order.report_url and order.auth_code:
        candidate.psp_report_url = f"{order.report_url}?authCode={order.auth_code}"
    else:
        candidate.psp_report_url = order.report_url
    candidate.psp_inspection_count = order.inspection_count
    candidate.psp_violation_count = order.violation_count
    candidate.psp_crash_count = order.crash_count
    candidate.psp_oos_rate = order.oos_rate
    candidate.psp_raw_response = order.raw

    try:
        if order.status in ("clear", "review", "not-found"):
            pdf_bytes: bytes | None = None

            # Prefer the original FMCSA PDF over the locally-built one.
            if order.auth_code:
                try:
                    pdf_bytes = await psp_svc.download_report_pdf(
                        order.auth_code,
                    )
                    if pdf_bytes:
                        logger.info(
                            "psp_fmcsa_pdf_downloaded",
                            candidate_id=candidate.id,
                            size_bytes=len(pdf_bytes),
                        )
                except Exception:
                    logger.warning(
                        "psp_fmcsa_pdf_download_failed",
                        candidate_id=candidate.id,
                        exc_info=True,
                    )

            # Fallback: build PDF from the raw JSON response.
            if not pdf_bytes:
                logger.info(
                    "psp_pdf_building_from_template",
                    candidate_id=candidate.id,
                    reason="fmcsa_download_unavailable"
                    if order.auth_code
                    else "no_auth_code",
                )
                pdf_bytes = await asyncio.to_thread(
                    build_psp_pdf, candidate, order.raw or {}, order
                )

            filename = f"PSP_{candidate.last_name or 'driver'}_{order.order_id}.pdf"
            _, doc_id = await attach_screening_report(
                db,
                candidate,
                pdf_bytes,
                document_type=PSP_REPORT_DOC_TYPE,
                filename=filename,
                uploaded_by_id=str(current_user.id),
            )
            candidate.psp_report_document_id = doc_id
    except Exception as exc:
        logger.error(
            "psp_pdf_attach_failed",
            candidate_id=candidate.id,
            order_id=order.order_id,
            error=str(exc),
        )

    await candidate.save(db)

    # Branch 1: audit task when application was already submitted.
    try:
        from fleetmule_core.services.psp_employment_service import (
            process_psp_employment_after_check,
        )

        await process_psp_employment_after_check(
            db,
            driver=candidate,
            order=order,
            actor_id=current_user.id,
        )
    except Exception:
        logger.exception(
            "psp_employment_after_check_failed",
            candidate_id=candidate.id,
            order_id=order.order_id,
        )

    # Audit trail
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="psp_check_initiated",
        description=f"PSP check initiated by {user_display_name(current_user)}",
        metadata_={
            "order_id": order.order_id,
            "status": order.status,
            "provider": psp_provider,
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # Debit the carrier-owner's prepaid balance for the PSP run (the order
    # was placed unless the provider returned an error). Never blocks.
    alert: BalanceAlert | None = None
    if order.status != "error":
        alert = await _debit_screening(
            db,
            client_id=client.id,
            candidate=candidate,
            kind="psp",
            actor=current_user,
            reference=order.order_id,
        )

    # Enqueue AI review + notification for terminal statuses
    if order.status in ("clear", "review", "not-found", "error"):
        from src.workers.tasks.screening_ai_review import run_screening_ai_review

        run_screening_ai_review.delay(
            driver_id=candidate.id,
            screening_type="psp",
            send_notification=True,
            document_id=getattr(candidate, "psp_report_document_id", None),
        )

    # Opportunistic composite score recompute after PSP result
    try:
        from src.utils.broker_dispatch import dispatch_off_request
        from src.workers.tasks.driver_scoring_sync import recompute_driver_score

        dispatch_off_request(
            "driver_score_recompute", recompute_driver_score.delay, candidate.id
        )
    except Exception:
        logger.warning(
            "composite_score_recompute_dispatch_failed_after_psp",
            candidate_id=candidate.id,
            exc_info=True,
        )

    out = ScreeningRunResult.model_validate(candidate)
    out.balance_alert = alert
    return out


@router.post(
    "/{candidate_id}/regenerate-psp-pdf",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="regenerate_psp_pdf",
    openapi_extra=agent_action(
        "file_document",
        brief="Rebuilds the candidate's PSP report PDF (re-downloads the FMCSA original within 5 days, else rebuilds from stored data) and files it. Does not order a new PSP.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def regenerate_psp_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Regenerate the PSP PDF report.

    Attempts to download the original FMCSA PDF if the report is still
    within the 5-day download window.  Falls back to rebuilding from
    the stored JSON response when the download is unavailable or expired.
    """
    from fleetmule_core.services.psp_service.base import PspOrderResult
    from fleetmule_core.services.psp_service.pdf import build_psp_pdf
    from fleetmule_core.services.screening_report_service import attach_screening_report

    # Which FMCSA payload to render from. A PSP run started through Molly
    # before the raw response was persisted has none, and refusing those was
    # the bug 940e715d fixed: the summary counts and driver identity are enough
    # for a report, and the detail tables simply render empty. Refuse only when
    # no PSP has ever been run — then there is nothing to report at all.
    raw_response = candidate.psp_raw_response
    if raw_response is None:
        if not candidate.psp_status and not candidate.psp_order_id:
            raise HTTPException(
                status_code=400,
                detail="No PSP check on record — run PSP to generate a report.",
            )
        raw_response = {}

    order = PspOrderResult(
        status=candidate.psp_status or "",
        order_id=candidate.psp_order_id or "",
        report_url=candidate.psp_report_url,
        inspection_count=candidate.psp_inspection_count,
        violation_count=candidate.psp_violation_count,
        crash_count=candidate.psp_crash_count,
        oos_rate=candidate.psp_oos_rate,
        raw=raw_response,
        auth_code=None,
    )

    try:
        pdf_bytes: bytes | None = None

        # Try downloading the original FMCSA PDF if within the 5-day window.
        # FMCSA PSP reports expire 120 hours (5 days) after the /Records call.
        _PSP_REPORT_EXPIRY_HOURS = 120
        from fleetmule_core.services.psp_service.fmcsa_provider import extract_auth_code

        auth_code = extract_auth_code(raw_response)
        if auth_code and candidate.psp_ordered_at:
            ordered_at = candidate.psp_ordered_at
            # SQLite returns naive datetimes; treat them as UTC.
            if ordered_at.tzinfo is None:
                ordered_at = ordered_at.replace(tzinfo=UTC)
            expiry = ordered_at + timedelta(hours=_PSP_REPORT_EXPIRY_HOURS)
            if datetime.now(UTC) < expiry:
                from fleetmule_core.services.psp_service import (
                    get_psp_service as _get_psp,
                )

                try:
                    pdf_bytes = await _get_psp().download_report_pdf(
                        auth_code,
                    )
                    if pdf_bytes:
                        logger.info(
                            "psp_regenerate_fmcsa_pdf_downloaded",
                            candidate_id=candidate.id,
                            size_bytes=len(pdf_bytes),
                        )
                except Exception:
                    logger.warning(
                        "psp_regenerate_fmcsa_pdf_download_failed",
                        candidate_id=candidate.id,
                        exc_info=True,
                    )
            else:
                logger.info(
                    "psp_regenerate_report_expired",
                    candidate_id=candidate.id,
                )

        # Fallback: build from the stored JSON response.
        if not pdf_bytes:
            pdf_bytes = await asyncio.to_thread(
                build_psp_pdf, candidate, raw_response, order
            )

        filename = f"PSP_{candidate.last_name or 'driver'}_{candidate.psp_order_id or 'unknown'}.pdf"
        _, doc_id = await attach_screening_report(
            db,
            candidate,
            pdf_bytes,
            document_type=PSP_REPORT_DOC_TYPE,
            filename=filename,
            uploaded_by_id=str(current_user.id),
        )
    except Exception as exc:
        logger.error(
            "psp_pdf_regenerate_failed",
            candidate_id=candidate.id,
            order_id=candidate.psp_order_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail="PDF regeneration failed. Please try again or contact support.",
        ) from exc

    candidate.psp_report_document_id = doc_id
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="psp_pdf_regenerated",
        description=f"PSP PDF regenerated by {user_display_name(current_user)}",
        metadata_={
            "order_id": candidate.psp_order_id,
            "document_id": doc_id,
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/backfill-mvr-pdf",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="backfill_mvr_pdf",
    openapi_extra=agent_action(
        "file_document",
        brief="Fetches and files the MVR report PDF for an already-completed MVR order (TazWorks, AccuSource or StarPoint). Orders nothing new. Needs an MVR order on file.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def backfill_mvr_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Backfill the MVR PDF for a previously-completed order (per stored provider)."""
    from fleetmule_core.integrations.accusource import (
        AccuSourceCredentialsError,
        build_accusource_client,
    )
    from fleetmule_core.services.mvr_service import get_tazworks_mvr_service
    from fleetmule_core.services.mvr_service.accusource_provider import (
        AccuSourceMVRService,
    )
    from fleetmule_core.services.screening_report_service import attach_screening_report

    if candidate.mvr_order_id is None:
        raise HTTPException(status_code=400, detail="No MVR order on file.")

    if candidate.mvr_report_document_id is not None:
        # Already attached — return current state (idempotent)
        return candidate

    provider = (candidate.mvr_provider or "").strip().lower()
    starpoint_redis: Any | None = None
    if provider == "tazworks":
        mvr_service = get_tazworks_mvr_service()
        unavailable_detail = (
            "MVRCheck.com report not available yet — try again shortly."
        )
        service_label = "MVRCheck.com"
    elif provider == "accusource":
        try:
            mvr_service = AccuSourceMVRService(
                client=await build_accusource_client(db, client.id)
            )
        except AccuSourceCredentialsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        unavailable_detail = "AccuSource report not available yet — try again shortly."
        service_label = "AccuSource"
    elif provider == "starpoint":
        from fleetmule_core.services.mvr_service.starpoint_provider import (
            build_starpoint_mvr_service,
        )
        from fleetmule_core.services.screening_account_service import (
            ScreeningAccountError,
        )

        if candidate.mvr_status in (None, "pending"):
            # The order has not been marked complete yet — StarPoint's own
            # report view still returns the "STATE IS DOWN / DO NOT
            # RE-ORDER" placeholder for anything short of Complete, and
            # filing that as the driver's MVR report is exactly what this
            # route exists to prevent. Wait for the poller or a manual
            # refresh-mvr to resolve a real status before backfilling.
            raise HTTPException(
                status_code=409,
                detail=(
                    "StarPoint MVR report is not ready yet — do not "
                    "re-order. Wait for the order to complete and try again."
                ),
            )

        starpoint_redis = _starpoint_redis_client()
        try:
            mvr_service = await build_starpoint_mvr_service(
                db,
                client.id,
                redis=starpoint_redis,
                capsolver_api_key=_starpoint_capsolver_api_key(),
            )
        except ScreeningAccountError as exc:
            raise HTTPException(status_code=400, detail=exc.message) from exc
        unavailable_detail = "StarPoint report not available yet — try again shortly."
        service_label = "StarPoint"
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unknown or missing MVR provider on this order; cannot backfill PDF. "
                "Expected 'tazworks', 'accusource' or 'starpoint'."
            ),
        )

    try:
        try:
            pdf_bytes = await mvr_service.get_order_report_pdf(candidate.mvr_order_id)
        except Exception as exc:
            logger.error(
                "mvr_report_fetch_failed",
                candidate_id=candidate.id,
                provider=provider,
                error=str(exc),
            )
            raise HTTPException(
                status_code=502,
                detail=f"{service_label} MVR report service is unavailable. Please try again later.",
            ) from None

        if pdf_bytes is None:
            raise HTTPException(status_code=502, detail=unavailable_detail)

        if provider == "starpoint":
            from fleetmule_core.integrations.starpoint.failures import (
                StarpointOperationError,
            )
            from fleetmule_core.integrations.starpoint.parse import parse_mvr_pdf

            try:
                report = parse_mvr_pdf(pdf_bytes)
            except StarpointOperationError as exc:
                logger.error(
                    "starpoint_backfill_pdf_parse_failed",
                    candidate_id=candidate.id,
                    order_id=candidate.mvr_order_id,
                    exc_info=True,
                )
                raise HTTPException(
                    status_code=400,
                    detail=exc.summary.detail,
                ) from exc

            if report.is_pending_placeholder:
                # "Complete" per Search.aspx but the report generator has not
                # caught up — never file this as the driver's MVR report.
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "StarPoint MVR report is not ready yet — do not "
                        "re-order. Try again shortly."
                    ),
                )

        filename = f"MVR_{candidate.last_name or 'driver'}_{candidate.mvr_order_id}.pdf"
        _, doc_id = await attach_screening_report(
            db,
            candidate,
            pdf_bytes,
            document_type=MVR_REPORT_DOC_TYPE,
            filename=filename,
            uploaded_by_id=str(current_user.id),
        )

        candidate.mvr_report_document_id = doc_id
        await candidate.save(db)

        activity = CandidateActivity(
            driver_id=candidate.id,
            type="mvr_pdf_backfilled",
            description=f"MVR PDF backfilled by {user_display_name(current_user)}",
            metadata_={
                "order_guid": candidate.mvr_order_id,
                "document_id": doc_id,
                "provider": provider,
            },
            actor_id=str(current_user.id),
        )
        await activity.save(db)

        return candidate
    finally:
        if starpoint_redis is not None:
            await starpoint_redis.aclose()


@router.post(
    "/{candidate_id}/backfill-drug-pdf",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="backfill_drug_pdf",
    openapi_extra=agent_action(
        "file_document",
        brief="Fetches and files the AccuSource drug-test report PDF for an existing order. AccuSource only; orders nothing new. No-op if already filed.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def backfill_drug_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Backfill drug-report PDF explicitly per provider (AccuSource only today)."""
    from fleetmule_core.integrations.accusource import (
        AccuSourceCredentialsError,
        build_accusource_client,
    )
    from fleetmule_core.services.screening_report_service import attach_screening_report

    notes = dict(candidate.drug_test_notes or {})
    provider = str(notes.get("provider") or "").strip().lower()

    # AccuSource-only backfill path
    if provider and provider != "accusource":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Drug PDF backfill is only supported for AccuSource "
                f"(got '{provider}')."
            ),
        )

    profile_id = str(notes.get("profile_id") or "").strip()
    if not profile_id:
        raise HTTPException(
            status_code=400,
            detail="No AccuSource drug-test profile on file.",
        )

    if notes.get("drug_report_document_id"):
        return candidate

    status = (candidate.drug_test_status or "").lower()
    if status not in ("results_ready", "passed", "failed", "scheduled"):
        raise HTTPException(
            status_code=400,
            detail="Drug report can only be backfilled after an AccuSource order.",
        )

    try:
        as_client = await build_accusource_client(db, client.id)
    except AccuSourceCredentialsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    pdf_bytes = None
    report_url = notes.get("drug_report_url")
    try:
        if report_url:
            pdf_bytes = await as_client.download_report_url(str(report_url))
        if not pdf_bytes:
            pdf_bytes = await as_client.get_drug_report_pdf(profile_id)
    except Exception as exc:
        logger.error(
            "drug_report_fetch_failed",
            candidate_id=candidate.id,
            profile_id=profile_id,
            provider="accusource",
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail="AccuSource drug report service is unavailable. Please try again later.",
        ) from None

    if pdf_bytes is None:
        raise HTTPException(
            status_code=502,
            detail="AccuSource drug report not available yet — try again shortly.",
        )

    filename = f"DrugTest_{candidate.last_name or 'driver'}_{profile_id}.pdf"
    _, doc_id = await attach_screening_report(
        db,
        candidate,
        pdf_bytes,
        document_type="Pre-employment drug test results",
        filename=filename,
        uploaded_by_id=str(current_user.id),
    )

    notes["drug_report_document_id"] = doc_id
    notes["provider"] = "accusource"
    candidate.drug_test_notes = notes
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="drug_pdf_backfilled",
        description=f"Drug test PDF backfilled by {user_display_name(current_user)}",
        metadata_={
            "profile_id": profile_id,
            "document_id": doc_id,
            "provider": "accusource",
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.get(
    "/{candidate_id}/psp",
    response_model=VerificationResult,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_psp_status",
    openapi_extra=agent_brief(
        "Returns the stored PSP status, result, inspection/violation/crash counts, out-of-service rate and report link. run_psp orders; refresh_psp re-reads.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_psp_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
) -> Any:
    """Get current PSP verification status and aggregate stats."""
    return VerificationResult(
        verification_type="psp",
        status=candidate.psp_status,
        result=candidate.psp_result,
        requested_at=candidate.psp_ordered_at,
        completed_at=candidate.psp_completed_at,
        report_url=candidate.psp_report_url,
        inspection_count=candidate.psp_inspection_count,
        violation_count=candidate.psp_violation_count,
        crash_count=candidate.psp_crash_count,
        oos_rate=candidate.psp_oos_rate,
    )


@router.post(
    "/{candidate_id}/refresh-psp",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="refresh_psp",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Returns the stored PSP result without a new FMCSA order (free). A new order is run_psp.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates."
        },
    ),
)
async def refresh_psp(
    candidate: CandidateDep,
) -> Any:
    """Return the cached PSP result without issuing a new FMCSA order.

    FMCSA PSP is synchronous — results are always terminal on first call.
    There is never a pending state to poll, so re-ordering would just
    consume a paid FMCSA credit for no benefit.
    """
    if candidate.psp_status is None:
        raise HTTPException(
            status_code=400,
            detail="No PSP check has been run for this candidate.",
        )
    return candidate


@router.post(
    "/{candidate_id}/complete-step",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="complete_step_manually",
    openapi_extra=agent_action(
        "advance_stage",
        brief="Marks a hiring step done (passed/clear) by hand WITHOUT running the check. Only on the user's say-so; not mid-Clearinghouse run. Undo: undo_step_completion.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "step": "Which step to mark done: cdl_review, clearinghouse, psp, mvr, background, drug_test, contracts, orientation, road_test or insurance_notification.",
            "notes": "Why it was marked by hand; kept in the activity log (and as CDL review notes for cdl_review).",
        },
    ),
)
async def complete_step_manually(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: MarkStepCompleteRequest,
) -> Any:
    """Manually mark any hiring pipeline step as complete."""
    try:
        return await hiring_service.complete_step_manually(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            step=body.step,
            notes=body.notes,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "complete_step_failed",
            client_id=client.id,
            user_id=current_user.id,
            step=body.step,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to complete step",
        ) from exc


@router.post(
    "/{candidate_id}/undo-step",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="undo_step_completion",
    openapi_extra=agent_action(
        "advance_stage",
        brief="Clears a hiring step's result so it reads not done. MVR drops its report; drug test wipes order data to re-order. PSP can't be undone once run. Confirm first.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "step": "Which step to clear: cdl_review, clearinghouse, psp, mvr, background, drug_test, contracts, orientation, road_test or insurance_notification.",
            "notes": "Why it is being undone; kept in the activity log.",
        },
    ),
)
async def undo_step_completion(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: MarkStepCompleteRequest,
) -> Any:
    """Clear a hiring pipeline step's completion marker."""
    try:
        return await hiring_service.undo_step_completion(
            db,
            actor=current_user,
            client_id=client.id,
            candidate=candidate,
            step=body.step,
            notes=body.notes,
        )
    except DomainValidationError as exc:
        _raise_domain_error(exc)
    except DomainPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        ) from None


@router.post(
    "/{candidate_id}/orientation/schedule",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="schedule_orientation",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records the orientation date and sets the step to scheduled. Sends nothing, books nothing outside Fleetmule. Result: record_orientation_result.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "scheduled_date": "Orientation date, ISO date YYYY-MM-DD.",
            "notes": "Optional comment saved with the schedule (location, time, who runs it).",
        },
    ),
)
async def schedule_orientation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: OrientationScheduleRequest,
) -> Any:
    """Schedule orientation for a candidate."""
    return await hiring_service.schedule_orientation(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        scheduled_date=body.scheduled_date,
        notes=body.notes,
    )


@router.put(
    "/{candidate_id}/orientation/result",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="record_orientation_result",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records orientation as completed or no_show; form data also files a Post-Orientation Summary PDF. Completed may auto-advance the stage. Sends nothing.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "result": "completed or no_show.",
            "notes": "Optional comment saved with the result.",
            "session_date": "Date the orientation took place, printed as given on the summary PDF (e.g. 10/08/2026). Defaults to today.",
            "instructor_name": "Name of the instructor who ran the session.",
            "location": "Where the orientation was held.",
            "duration_hours": "Length of the session in hours, e.g. 4.5.",
            "cdl_number": "CDL number to print on the summary; defaults to the one on the candidate's record.",
            "cdl_state": "Two-letter state of the CDL to print; defaults to the candidate's.",
            "years_of_experience": "Driver's years of driving experience, a number.",
            "prior_carrier": "Name of the driver's previous carrier.",
            "accident_history_reviewed": "True if the driver's accident history was reviewed with them. Default false.",
            "violation_history_reviewed": "True if the driver's violation history was reviewed with them. Default false.",
            "driving_history_notes": "Instructor's notes on the driver's history.",
            "topics_covered": "List of {topic, covered (bool), notes} for each orientation topic.",
            "pti_performance": "Pre-trip inspection performance: satisfactory, needs_improvement or unsatisfactory.",
            "pti_notes": "Notes on the pre-trip inspection.",
            "skill_ratings": "List of {category, rating 1-5 (5 best), notes} for each skill assessed.",
            "risk_classification": "Instructor's risk rating of the driver: low, medium or high.",
            "instructor_narrative": "Instructor's written summary of the session.",
            "instructor_signature": "Instructor's signature as captured by the form. Do not make one up; only text the user supplies.",
            "instructor_signature_date": "Date the instructor signed, as text (e.g. 10/08/2026).",
            "driver_signature": "Driver's signature as captured by the form. Do not make one up; only text the user supplies.",
            "driver_signature_date": "Date the driver signed, as text (e.g. 10/08/2026).",
        },
    ),
)
async def record_orientation_result(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: OrientationResultRequest,
) -> Any:
    """Record orientation result (completed or no_show).

    When the structured orientation form carries any data, generates a
    Post-Orientation Summary PDF and attaches it to the candidate's document
    profile before recording the result.
    """
    from fleetmule_core.services.docs.pdf import pdf_service
    from fleetmule_core.services.screening_report_service import (
        attach_screening_report,
    )

    form_fields = body.model_dump(exclude={"result", "notes"})
    has_form_data = any(v not in (None, [], "", False) for v in form_fields.values())

    if has_form_data:
        # PDF generation/attachment must never block recording the result
        # itself: on any failure, log loudly and continue — the summary PDF
        # can be regenerated later, a lost pass/fail result cannot.
        try:
            driver_name = f"{candidate.last_name}, {candidate.first_name}"
            if candidate.middle_name:
                driver_name += f" {candidate.middle_name[0]}"

            now = datetime.now(UTC)

            pdf_bytes = await asyncio.to_thread(
                pdf_service.generate_orientation_summary_pdf,
                driver_name=driver_name,
                cdl_number=body.cdl_number or candidate.license_number,
                cdl_state=body.cdl_state or candidate.license_state,
                carrier_name=client.name,
                session_date=body.session_date or now.strftime("%m/%d/%Y"),
                instructor_name=body.instructor_name,
                location=body.location,
                duration_hours=body.duration_hours,
                years_of_experience=body.years_of_experience,
                prior_carrier=body.prior_carrier,
                accident_history_reviewed=body.accident_history_reviewed,
                violation_history_reviewed=body.violation_history_reviewed,
                driving_history_notes=body.driving_history_notes,
                topics_covered=form_fields["topics_covered"],
                pti_performance=body.pti_performance,
                pti_notes=body.pti_notes,
                skill_ratings=form_fields["skill_ratings"],
                risk_classification=body.risk_classification,
                instructor_narrative=body.instructor_narrative,
                overall_result=body.result,
                instructor_signature=body.instructor_signature,
                instructor_signature_date=body.instructor_signature_date,
                driver_signature=body.driver_signature,
                driver_signature_date=body.driver_signature_date,
            )

            filename = f"orientation_summary_{candidate.last_name}_{now:%Y%m%d}.pdf"

            await attach_screening_report(
                db,
                candidate,
                pdf_bytes,
                document_type="Orientation Summary",
                filename=filename,
                uploaded_by_id=str(current_user.id),
            )
        except Exception:
            await db.rollback()
            logger.exception(
                "orientation_summary_pdf_failed",
                candidate_id=candidate.id,
                client_id=client.id,
            )

    return await hiring_service.record_orientation_result(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        result=body.result,
        notes=body.notes,
        form_data=form_fields if has_form_data else None,
    )


@router.post(
    "/{candidate_id}/road-test/schedule",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="schedule_road_test",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records the road-test date for a candidate and sets the step to scheduled. Sends nothing and books nothing outside Fleetmule. Result: record_road_test_result.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "scheduled_date": "Road test date, ISO date YYYY-MM-DD.",
            "notes": "Optional comment saved with the schedule (location, time, examiner).",
        },
    ),
)
async def schedule_road_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: RoadTestScheduleRequest,
) -> Any:
    """Schedule road test for a candidate."""
    return await hiring_service.schedule_road_test(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        scheduled_date=body.scheduled_date,
        notes=body.notes,
    )


@router.put(
    "/{candidate_id}/road-test/result",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="record_road_test_result",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records the road test as passed or failed; form data also files the Road Test Examination PDF (49 CFR 391.31). Passed may auto-advance the stage. Sends nothing.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "result": "passed or failed.",
            "notes": "Optional comment saved with the result.",
            "examiner_name": "Name of the examiner who gave the road test.",
            "vehicle_type": "Type of vehicle driven for the test, e.g. tractor-trailer.",
            "trailer_type": "Type of trailer used, e.g. dry van; blank if none.",
            "unit_number": "Unit number of the truck used for the test.",
            "license_number": "CDL number to print on the form; defaults to the one on the candidate's record.",
            "pre_trip_inspection": "List of {item, result satisfactory|unsatisfactory, notes} for the pre-trip inspection checklist.",
            "on_road_skills": "List of {item, result satisfactory|unsatisfactory, notes} for the on-road skills checklist.",
            "driving_habits": "List of {item, result satisfactory|unsatisfactory, notes} for the driving-habits checklist.",
            "remarks": "Examiner's overall remarks.",
            "examiner_signature": "Examiner's signature as captured by the form. Do not make one up; only text the user supplies.",
            "examiner_signature_date": "Date the examiner signed, as text (e.g. 10/08/2026).",
            "driver_signature": "Driver's signature as captured by the form. Do not make one up; only text the user supplies.",
            "driver_signature_date": "Date the driver signed, as text (e.g. 10/08/2026).",
        },
    ),
)
async def record_road_test_result(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: RoadTestResultRequest,
) -> Any:
    """Record road test result (passed or failed).

    When the structured road test form carries any data, generates a Driver's
    Road Test Examination PDF (49 CFR 391.31) and attaches it to the
    candidate's document profile before recording the result.
    """
    from fleetmule_core.services.docs.pdf import pdf_service
    from fleetmule_core.services.screening_report_service import (
        attach_screening_report,
    )

    form_fields = body.model_dump(exclude={"result", "notes"})
    has_form_data = any(v not in (None, [], "", False) for v in form_fields.values())

    if has_form_data:
        # PDF generation/attachment must never block recording the result
        # itself: on any failure, log loudly and continue — the road test PDF
        # can be regenerated later, a lost pass/fail result cannot.
        try:
            driver_name = f"{candidate.last_name}, {candidate.first_name}"
            if candidate.middle_name:
                driver_name += f" {candidate.middle_name[0]}"

            now = datetime.now(UTC)

            pdf_bytes = await asyncio.to_thread(
                pdf_service.generate_road_test_pdf,
                driver_name=driver_name,
                license_number=body.license_number or candidate.license_number,
                carrier_name=client.name,
                examiner_name=body.examiner_name,
                vehicle_type=body.vehicle_type,
                trailer_type=body.trailer_type,
                unit_number=body.unit_number,
                pre_trip_inspection=form_fields["pre_trip_inspection"],
                on_road_skills=form_fields["on_road_skills"],
                driving_habits=form_fields["driving_habits"],
                overall_result=body.result,
                remarks=body.remarks,
                examiner_signature=body.examiner_signature,
                examiner_signature_date=body.examiner_signature_date,
                driver_signature=body.driver_signature,
                driver_signature_date=body.driver_signature_date,
                test_date=now.strftime("%m/%d/%Y"),
            )

            filename = f"road_test_{candidate.last_name}_{now:%Y%m%d}.pdf"

            await attach_screening_report(
                db,
                candidate,
                pdf_bytes,
                document_type="Road Test Certificate",
                filename=filename,
                uploaded_by_id=str(current_user.id),
            )
        except Exception:
            await db.rollback()
            logger.exception(
                "road_test_pdf_failed",
                candidate_id=candidate.id,
                client_id=client.id,
            )

    return await hiring_service.record_road_test_result(
        db,
        actor=current_user,
        client_id=client.id,
        candidate=candidate,
        result=body.result,
        notes=body.notes,
        form_data=form_fields if has_form_data else None,
    )


@router.post(
    "/{candidate_id}/send-sms",
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="send_sms",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Texts the candidate now (hiring template or custom_message). Only with SMS consent on record; can't be unsent. Links: send_application / send_consents.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "sms_type": "Template: application_received, documents_needed, welcome, offer_extended, screening_started, screening_completed, mvr_passed, mvr_failed, psp_passed, psp_failed, background_passed, background_failed, clearinghouse_passed, clearinghouse_failed, clearinghouse_consent_needed. Any other value sends custom_message. Not application_link, consent_link, interview_scheduled or stage_update: they need details this call cannot pass.",
            "custom_message": "The exact text to send. Used only when sms_type is not one of the templates; ignored for a template. Keep it short and plain.",
        },
    ),
)
async def send_sms(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    body: SendSmsRequest,
) -> Any:
    """Send an SMS to the candidate using a hiring template."""
    sms_service = get_sms_service()
    try:
        await sms_service.send_hiring_sms(
            candidate,
            body.sms_type,
            {
                "candidateName": f"{candidate.first_name} {candidate.last_name}",
                "clientName": client.name,
                "customMessage": body.custom_message,
            },
        )
    except SmsNotConfiguredError as exc:
        raise HTTPException(
            status_code=503,
            detail="Text messaging isn't available for this account yet. Contact Fleetmule support.",
        ) from exc
    except SmsInvalidNumberError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid or missing phone number: {exc}",
        ) from exc
    except SmsAuthenticationError as exc:
        raise HTTPException(
            status_code=502,
            detail="SMS service authentication failed. Contact your administrator.",
        ) from exc
    except SmsDeliveryError as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to deliver SMS. Please check the recipient's phone number and try again.",
        ) from exc
    return {"success": True}


# ──────────────────────────────────────────────
# Hiring Flags
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/flags",
    response_model=HiringFlagRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="create_flag",
    openapi_extra=agent_action(
        "add_note",
        brief="Flags a candidate for review (type, severity, message) and notifies the carrier's staff. Does not tell the candidate or move their stage. To-dos are tasks.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "type": "Kind of concern: safety, compliance or manual_review.",
            "severity": "Severity label, free text, default 'warning' (e.g. warning, critical).",
            "message": "Why the candidate is flagged; shown to staff in the notification and activity log.",
        },
    ),
)
async def create_flag(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
    flag_in: HiringFlagCreate,
) -> Any:
    """Flag a candidate with a reason."""
    from fleetmule_core.models.candidate import HiringFlag
    from fleetmule_core.services.notification_service import notify_candidate_flagged

    flag = HiringFlag(driver_id=candidate.id, **flag_in.model_dump())
    await flag.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="flagged",
        description=f"Candidate flagged ({flag_in.type.value}): {flag_in.message}",
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    await notify_candidate_flagged(
        client_id=candidate.client_id,
        candidate_id=candidate.id,
        candidate_name=f"{candidate.first_name} {candidate.last_name}",
        reason=flag_in.message,
        db=db,
    )

    return flag


# ──────────────────────────────────────────────
# CDL Scan
# ──────────────────────────────────────────────

MAX_CDL_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post(
    "/scan-cdl",
    response_model=CDLScanResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="scan_candidate_cdl",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Reads a CDL photo (front, optional back) with AI and returns licence and address fields, with quality warnings. Saves nothing; feed it to create_candidate.",
    ),
)
async def scan_cdl(
    current_user: CurrentUser,
    client: ClientDep,
    front: UploadFile = File(..., description="Front of CDL image"),
    back: UploadFile | None = File(None, description="Back of CDL image (optional)"),
) -> Any:
    """Scan CDL front (and optional back) to extract candidate data. No DB writes."""
    from fleetmule_core.services.docs.documents import (
        detect_document_type,
        extract_cdl_data,
        preprocess_image,
    )

    front_bytes = await read_upload(
        front,
        max_bytes=MAX_CDL_FILE_SIZE,
        too_large_detail="File too large (max 10 MB)",
    )
    require_scannable(front_bytes, front.content_type)

    processed_front = preprocess_image(front_bytes)

    doc_validation = await detect_document_type(processed_front)
    quality_issues = list(doc_validation.quality_issues)

    cdl_data = await extract_cdl_data(processed_front)

    if back:
        back_bytes = await read_upload(
            back,
            max_bytes=MAX_CDL_FILE_SIZE,
            too_large_detail="File too large (max 10 MB)",
            allow_empty=True,
        )
        if back_bytes:
            require_scannable(back_bytes, back.content_type)
            processed_back = preprocess_image(back_bytes)
            back_validation = await detect_document_type(processed_back)
            quality_issues.extend(back_validation.quality_issues)

            try:
                back_data = await extract_cdl_data(processed_back)
                if back_data.endorsements:
                    all_e = set(cdl_data.endorsements) | set(back_data.endorsements)
                    cdl_data.endorsements = sorted(all_e)
                supplement_fields = (
                    "first_name",
                    "middle_name",
                    "last_name",
                    "date_of_birth",
                    "license_number",
                    "state",
                    "expiration_date",
                    "cdl_class",
                    "address_street",
                    "address_city",
                    "address_state",
                    "address_zip",
                )
                for field in supplement_fields:
                    if not getattr(cdl_data, field) and getattr(back_data, field):
                        setattr(cdl_data, field, getattr(back_data, field))
            except Exception:
                logger.warning("cdl_back_extraction_failed", exc_info=True)

    exp = cdl_data.expiration_date
    return CDLScanResult(
        first_name=cdl_data.first_name,
        middle_name=cdl_data.middle_name,
        last_name=cdl_data.last_name,
        date_of_birth=(str(cdl_data.date_of_birth) if cdl_data.date_of_birth else None),
        license_number=cdl_data.license_number,
        license_state=cdl_data.state,
        license_class=cdl_data.cdl_class,
        license_expiry=str(exp) if exp else None,
        license_issue_date=(str(cdl_data.issue_date) if cdl_data.issue_date else None),
        street_address=cdl_data.address_street,
        city=cdl_data.address_city,
        state_province=cdl_data.address_state,
        zip_postal=cdl_data.address_zip,
        endorsements=cdl_data.endorsements,
        confidence_score=cdl_data.confidence_score,
        document_type=doc_validation.document_type,
        quality_issues=quality_issues,
        is_limited_term=cdl_data.is_limited_term,
    )


# ---------------------------------------------------------------------------
# AI Screening Review endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/{candidate_id}/cdl-documents",
    response_model=list[CdlDocumentItem],
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="get_cdl_documents",
    openapi_extra=agent_brief(
        "Returns 15-minute view links for the candidate's CDL Front and Back images on file. Read-only. AI check of them: ai_cdl_review.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def get_cdl_documents(
    db: AsyncSessionDep,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Return CDL Front/Back document presigned view URLs for the candidate."""
    from fleetmule_core.integrations.s3.s3_service import get_s3_service
    from fleetmule_core.models.document import EntityDocument, EntityType
    from sqlalchemy.orm import selectinload

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == candidate.id,
            EntityDocument.document_type.in_(["CDL Front", "CDL Back"]),
        )
        .options(selectinload(EntityDocument.files))
    )
    result = await db.execute(stmt)
    docs = result.scalars().all()

    s3_service = get_s3_service()
    items = []
    for doc in docs:
        for f in doc.files:
            # Markup is never previewed inline — an uploaded .html would
            # otherwise render as a page from the storage origin (stored XSS).
            url = s3_service.get_presigned_download_url(
                f.s3_key,
                expiration=900,
                disposition=(
                    "attachment" if is_inline_unsafe(f.mime_type) else "inline"
                ),
            )
            items.append(
                {
                    "document_type": doc.document_type,
                    "file_id": f.id,
                    "url": url,
                    "filename": f.filename,
                    "mime_type": f.mime_type or "image/jpeg",
                }
            )

    return items


@router.post(
    "/{candidate_id}/ai-cdl-review",
    response_model=ScreeningReviewResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="ai_cdl_review",
    openapi_extra=agent_action(
        "spend_credits",
        brief="AI-reviews the candidate's CDL images (uses AI credits) and SAVES the verdict: pass = CDL step verified, flag_for_review = failed. Needs CDL images on file.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
        },
    ),
)
async def ai_cdl_review(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Run AI review of candidate's CDL documents. Returns structured review."""
    from fleetmule_core.integrations.s3.s3_service import get_s3_service
    from fleetmule_core.models.document import EntityDocument, EntityType
    from fleetmule_core.services.screening_review import (
        MODEL_NAME as SCREENING_MODEL_NAME,
    )
    from fleetmule_core.services.screening_review import (
        review_cdl,
    )
    from fleetmule_core.services.usage.constants import (
        CATEGORY_DOCUMENT_AI,
        SOURCE_SCREENING_REVIEW,
    )
    from fleetmule_core.services.usage.usage_service import record_usage
    from sqlalchemy.orm import selectinload
    from sqlalchemy.orm.attributes import flag_modified

    settings = get_settings()
    google_api_key: str | None = None
    if settings.GOOGLE_API_KEY is not None:
        google_api_key = settings.GOOGLE_API_KEY.get_secret_value()
    if not google_api_key and settings.AGENTS_CONFIG:
        google_api_key = settings.AGENTS_CONFIG.get("google_api_key")

    if not google_api_key:
        raise HTTPException(status_code=503, detail="AI service not configured")

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == candidate.id,
            EntityDocument.document_type.in_(["CDL Front", "CDL Back"]),
        )
        .options(selectinload(EntityDocument.files))
    )
    result = await db.execute(stmt)
    docs = result.scalars().all()

    if not docs:
        raise HTTPException(status_code=404, detail="No CDL documents found")

    s3_service = get_s3_service()
    cdl_images: list[bytes] = []
    for doc in docs:
        for f in doc.files:
            img_bytes = await asyncio.to_thread(s3_service.download_file, f.s3_key)
            if img_bytes:
                cdl_images.append(img_bytes)

    if not cdl_images:
        raise HTTPException(status_code=404, detail="Could not download CDL images")

    carrier_requirements: str | None = None
    if client.settings:
        hr = client.settings.get("hiring_requirements")
        if isinstance(hr, dict):
            carrier_requirements = hr.get("cdl_review")
        elif isinstance(hr, str):
            carrier_requirements = hr  # backward compat

    candidate_info = {
        "license_number": candidate.license_number,
        "license_state": candidate.license_state,
        "license_class": candidate.license_class,
        "license_expiry": str(candidate.license_expiry)
        if candidate.license_expiry
        else None,
        "date_of_birth": str(candidate.date_of_birth)
        if candidate.date_of_birth
        else None,
    }

    try:
        outcome = await review_cdl(
            google_api_key=google_api_key,
            candidate_name=f"{candidate.first_name} {candidate.last_name}",
            cdl_images=cdl_images,
            carrier_requirements=carrier_requirements,
            candidate_info=candidate_info,
        )
        review_result, input_tokens, output_tokens = outcome
        # The model that answered, which differs from the profile's primary
        # after a fallback.
        answered_by = getattr(outcome, "model_spec", None) or SCREENING_MODEL_NAME
        review_cost = getattr(outcome, "cost", None)
    except Exception:
        logger.error("ai_cdl_review_failed", exc_info=True)
        raise HTTPException(status_code=503, detail="AI review failed") from None

    reviews = dict(candidate.ai_screening_reviews or {})
    reviews["cdl_review"] = {
        "summary": review_result.summary,
        "decision": review_result.decision,
        "key_findings": review_result.key_findings,
        "risk_factors": review_result.risk_factors,
        "reviewed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": answered_by,
    }
    candidate.ai_screening_reviews = reviews
    flag_modified(candidate, "ai_screening_reviews")

    # Auto-update CDL step status based on AI decision.
    # The user just triggered the AI review, so always apply the verdict.
    # They can still override manually via "Mark Complete" / "Mark Undone".
    if review_result.decision == "flag_for_review":
        candidate.cdl_review_status = "failed"
        candidate.cdl_review_notes = f"AI flagged: {review_result.summary[:200]}"
    elif review_result.decision == "pass":
        candidate.cdl_review_status = "verified"
        candidate.cdl_review_notes = None

    await candidate.save(db)

    await record_usage(
        db=db,
        carrier_id=client.id,
        user_id=current_user.id,
        category=CATEGORY_DOCUMENT_AI,
        source=SOURCE_SCREENING_REVIEW,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_spec=answered_by,
        cost_usd=review_cost,
    )

    return {
        "summary": review_result.summary,
        "decision": review_result.decision,
        "key_findings": review_result.key_findings,
        "risk_factors": review_result.risk_factors,
    }


_ASYNC_REVIEW_STEPS = {"mvr", "clearinghouse", "psp"}

# FK shortcuts: step_id → driver model field holding entity_document.id
_STEP_DOC_FK: dict[str, str] = {
    "mvr": "mvr_report_document_id",
    "psp": "psp_report_document_id",
}

# Document type strings per step (covers all known sources: screening attachment,
# required_documents.py constants, and AI auto-classification).
_STEP_DOC_TYPES: dict[str, list[str]] = {
    "mvr": ["MVR Report", "Pre-hire MVR report"],
    "psp": ["PSP Report", "PSP report"],
    "clearinghouse": [
        "clearinghouse_full_query",
        "clearinghouse_limited_query",
        "Clearinghouse Query Result",
        "Clearinghouse pre-employment query result",
    ],
}


@router.post(
    "/{candidate_id}/ai-review/{step_id}",
    response_model=AiReviewAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:hiring"],
    operation_id="ai_review_step",
    openapi_extra=agent_action(
        "spend_credits",
        brief="Queues an AI review (uses AI credits) of the candidate's MVR, PSP or Clearinghouse result or report; runs in the background. CDL has its own: ai_cdl_review.",
        params={
            "candidate_id": "Id of the candidate (a hiring-stage person); find it with list_candidates.",
            "step_id": "Which screening to review: mvr, psp or clearinghouse. It needs that screening's data or an uploaded report.",
        },
    ),
)
async def ai_review_step(
    step_id: str,
    db: AsyncSessionDep,
    client: ClientDep,
    candidate: CandidateDep,
) -> Any:
    """Trigger async AI review for a screening step (MVR, PSP, Clearinghouse).

    Enqueues a Celery task and returns 202 Accepted.
    For CDL review, use the dedicated POST /ai-cdl-review endpoint instead.
    """
    if step_id not in _ASYNC_REVIEW_STEPS:
        valid = ", ".join(sorted(_ASYNC_REVIEW_STEPS))
        raise HTTPException(
            status_code=400,
            detail=f"Invalid step: {step_id}. Valid steps: {valid}",
        )

    _STEP_STATUS_FIELDS = {
        "mvr": "mvr_status",
        "clearinghouse": "clearinghouse_status",
        "psp": "psp_status",
    }
    status_field = _STEP_STATUS_FIELDS.get(step_id)
    has_screening_data = (
        status_field and getattr(candidate, status_field, None) is not None
    )

    # Always look up a document for this step — pass it to the task so the
    # AI can review the actual PDF when one is available.
    document_id: int | None = None

    # Check FK shortcut first (MVR/PSP have direct document FKs)
    fk_field = _STEP_DOC_FK.get(step_id)
    if fk_field:
        document_id = getattr(candidate, fk_field, None)

    # Fallback: query EntityDocument by document type
    if not document_id:
        doc_types = _STEP_DOC_TYPES.get(step_id, [])
        if doc_types:
            from fleetmule_core.models.document import EntityDocument, EntityType

            stmt = (
                select(EntityDocument)
                .where(
                    EntityDocument.client_id == client.id,
                    EntityDocument.entity_type == EntityType.driver,
                    EntityDocument.entity_id == candidate.id,
                    EntityDocument.document_type.in_(doc_types),
                )
                .order_by(EntityDocument.created_at.desc())
                .limit(1)
            )
            result = await db.execute(stmt)
            doc = result.scalar_one_or_none()
            if doc:
                document_id = doc.id

    # Only raise 400 when NEITHER screening data NOR a document is available
    if not has_screening_data and not document_id:
        raise HTTPException(
            status_code=400,
            detail=f"No {step_id.upper()} screening data or uploaded report found. "
            f"Run the {step_id.upper()} screening or upload a report document first.",
        )

    from src.workers.tasks.screening_ai_review import run_screening_ai_review

    run_screening_ai_review.delay(
        driver_id=candidate.id,
        screening_type=step_id,
        send_notification=False,
        document_id=document_id,
    )

    return {"status": "accepted", "message": f"AI review for {step_id} has been queued"}
