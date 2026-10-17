# tests/conftest.py
# ruff: noqa: E402
# SQLModel monkey-patches AsyncSession.execute() to emit a DeprecationWarning
# on every call, even for column selects, aggregates, DML, and FOR UPDATE
# queries that legitimately cannot use session.exec().  Suppress all
# DeprecationWarning instances entirely — the legitimate ones from our own code
# are already resolved; these are all from SQLModel's monkey-patch or
# third-party packages (fastapi-pagination, fleetmule-core).
import warnings

# Pre-import authlib.deprecate so its ``simplefilter("always",
# AuthlibDeprecationWarning)`` runs BEFORE our ``ignore`` filter.
# Python checks filters LIFO (last-added first), so our filter at
# position 0 will take precedence over authlib's "always" filter.
import authlib.deprecate  # noqa: F401

warnings.filterwarnings("ignore", category=DeprecationWarning)

import faulthandler  # noqa: E402
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import boto3
import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.rbac.seed import seed_rbac_v2
from fleetmule_core.schemas.driver import CDLScanResult, DriverCreate
from fleetmule_core.services.notification_service import notify_document_uploaded
from httpx import ASGITransport, AsyncClient
from moto import mock_aws
from sqlalchemy import JSON, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    create_async_engine,
)
from sqlalchemy.ext.compiler import compiles
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession


@compiles(JSONB, "sqlite")
def compile_jsonb_sqlite(type_, compiler, **kw):
    return compiler.visit_JSON(JSON(), **kw)


from src.core.security import get_password_hash
from src.db import get_db
from src.db.models import (  # noqa: F401 — registers UC tables with SQLModel.metadata
    ChannelPhone,
    ChannelTelegram,
    ConversationStatus,
    DocumentRequest,
    UcAutomationRule,
    UcContact,
    UcContactInbox,
    UcConversation,
    UcConversationParticipant,
    UcInbox,
    UcInboxMember,
    UcMessage,
)
from src.main import app
from src.settings import Settings, get_settings

# A hung CI job is cancelled at its timeout and GitHub then returns no log for
# it, so the cause is never visible. faulthandler's watchdog runs in a C thread
# (it needs neither the GIL nor a live event loop), so it still fires when a
# test, a lingering thread or interpreter shutdown is stuck: every thread's
# stack goes to the job log well before the step's own timeout.
if os.environ.get("GITHUB_ACTIONS") == "true":
    faulthandler.dump_traceback_later(660, repeat=True, file=sys.__stderr__)

#: Whether the pinned ``fleetmule-core`` carries Molly's service identity and the
#: agent autonomy policy. ``users.is_service``, the identity service and the
#: policy arrive in one release, so one marker covers every test that needs them.
#: Keyed on the release having shipped rather than on a symbol a test reads, so a
#: later rename fails those tests instead of skipping them. Delete it in the
#: commit that moves the pin past that release.
AGENT_POLICY_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.agent_policy") is not None
)
requires_agent_policy_core = pytest.mark.skipif(
    not AGENT_POLICY_IN_CORE,
    reason="fleetmule-core pin predates the agent autonomy policy",
)

#: Whether the pinned ``fleetmule-core`` carries ENG-677's release: the date
#: filters on the people lists, ``drivers.license_issue_date``, and a
#: ``RetryingModel`` that moves on after a timed-out attempt instead of retrying
#: it. One release, so one marker, keyed on its module having shipped. Delete it
#: in the commit that moves the pin past that release, with
#: ``PERSON_DATE_FILTERS_IN_CORE`` in ``src/api/v1/person_date_params.py``.
ENG677_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.person_date_filters") is not None
)
requires_eng677_core = pytest.mark.skipif(
    not ENG677_IN_CORE,
    reason="fleetmule-core pin predates ENG-677's release",
)

#: Whether the pinned ``fleetmule-core`` carries ENG-809's release: the unit
#: notes search and the ``has_notes`` filter on the vehicle list. The release
#: adds no module, so this is keyed on the constant it ships rather than on
#: ``find_spec`` — and derived here rather than imported from
#: ``src.api.v1.endpoints.vehicles`` (which computes the identical check as
#: ``VEHICLE_NOTES_IN_CORE`` to decide whether the route takes the filter), for
#: the same import-order reason as ``PORTAL_LOGIN_IN_CORE`` below. Delete both
#: in the commit that moves the pin past that release.
ENG809_IN_CORE = (
    getattr(
        importlib.import_module("fleetmule_core.db.utils"),
        "VEHICLE_SEARCH_DESCRIPTION",
        None,
    )
    is not None
)
requires_eng809_core = pytest.mark.skipif(
    not ENG809_IN_CORE,
    reason="fleetmule-core pin predates ENG-809's release",
)

#: Whether the pinned ``fleetmule-core`` carries ENG-615's release: the vehicle
#: listing's ``exclude_status``, which is what lets the fleet list's "Active"
#: tab ask for every unit that is not ``inactive`` rather than for ``active``
#: alone. That release ships no module and no constant, only a keyword on
#: ``list_vehicles_stmt``, so this reads the signature — and reads it here
#: rather than importing ``VEHICLE_EXCLUDE_STATUS_IN_CORE`` from the endpoint,
#: for the same import-order reason as ``ENG809_IN_CORE`` above. Delete both in
#: the commit that moves the pin past that release.
ENG615_IN_CORE = (
    "exclude_status"
    in inspect.signature(
        importlib.import_module(
            "fleetmule_core.services.fleet_service"
        ).list_vehicles_stmt
    ).parameters
)
requires_eng615_core = pytest.mark.skipif(
    not ENG615_IN_CORE,
    reason="fleetmule-core pin predates ENG-615's release",
)

#: Whether the pinned ``fleetmule-core`` carries ENG-912's release: the holder's
#: address on ``CDLScanResult``. At an older core the scan routes pass it and
#: the schema drops it, so the response has no address to assert on. Keyed on
#: the field; fm-core's ``tests/schemas/test_cdl_scan_result.py`` pins its name,
#: so a rename there fails that suite rather than re-arming this skip. Delete it
#: in the commit that moves the pin past that release.
ENG912_IN_CORE = "street_address" in CDLScanResult.model_fields
requires_eng912_core = pytest.mark.skipif(
    not ENG912_IN_CORE,
    reason="fleetmule-core pin predates ENG-912's release",
)

#: Whether the pinned ``fleetmule-core`` carries ENG-907's release: a driver or
#: candidate created with a phone number and no email. Keyed on the behaviour —
#: email no longer required on ``DriverCreate`` — rather than on a symbol, so
#: it cannot be re-armed by a rename. Delete it in the commit that moves the
#: pin past that release.
ENG907_IN_CORE = not DriverCreate.model_fields["email"].is_required()
requires_eng907_core = pytest.mark.skipif(
    not ENG907_IN_CORE,
    reason="fleetmule-core pin predates ENG-907's release",
)

#: Whether the pinned ``fleetmule-core`` puts ``document_type`` / ``document_id``
#: and the stage codes on the ``document_uploaded`` / ``candidate_stage_changed``
#: events, and records a licence-mismatch refusal as ``screening_order_refused``
#: (P4R-13). Keyed on the ``notify_document_uploaded`` signature. Delete it in
#: the commit that moves the pin past that release.
P4R13_IN_CORE = "document_id" in inspect.signature(notify_document_uploaded).parameters
requires_p4r13_core = pytest.mark.skipif(
    not P4R13_IN_CORE,
    reason="fleetmule-core pin predates P4R-13's event payload enrichment",
)

#: Whether the pinned ``fleetmule-core`` carries the autonomy trust loop, which
#: is what writes ``ResolvedAgentPolicy.autonomy_lowered``. The schema reads
#: that field through a ``getattr`` fallback so the endpoint keeps working at an
#: older pin — and a fallback that answers for a *renamed* field answers ``{}``
#: for ever with nothing failing. Keyed on the release having shipped rather
#: than on the attribute a test reads, so once it has, a rename breaks the test
#: instead of skipping it. Delete it with the pin bump past that release.
TRUST_LOOP_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.agent_policy.trust_loop")
    is not None
)
requires_trust_loop_core = pytest.mark.skipif(
    not TRUST_LOOP_IN_CORE,
    reason="fleetmule-core pin predates the autonomy trust loop",
)

#: Whether the pinned ``fleetmule-core`` carries agent actions — the table, the
#: gate and the approvals — which ship in the release after the policy. The same
#: reasoning as above, and ``src/api/agent_action.py`` keys the app's own
#: mounting on the same check. Delete it with the pin bump past that release.
AGENT_ACTIONS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.agent_actions") is not None
)
requires_agent_actions_core = pytest.mark.skipif(
    not AGENT_ACTIONS_IN_CORE,
    reason="fleetmule-core pin predates agent actions",
)

#: Whether it also carries the approval surfaces' half — the agent events, the
#: Telegram decision buttons and the approvals listing — a release after agent
#: actions. ``src/api/agent_action.py`` keys the app on the same check; delete
#: it with the pin bump past that release.
APPROVAL_SURFACES_IN_CORE = AGENT_ACTIONS_IN_CORE and (
    importlib.util.find_spec("fleetmule_core.services.agent_actions.events") is not None
)
requires_approval_surfaces_core = pytest.mark.skipif(
    not APPROVAL_SURFACES_IN_CORE,
    reason="fleetmule-core pin predates the agent approval surfaces",
)

#: Whether it also carries Molly's per-user digest, which ships no earlier than
#: the activity feed it reports from. ``src/api/agent_action.py`` keys the digest
#: routes and beat on the same check; delete it with the pin bump past that
#: release.
AGENT_DIGEST_IN_CORE = APPROVAL_SURFACES_IN_CORE and all(
    importlib.util.find_spec(module) is not None
    for module in (
        "fleetmule_core.services.agent_activity_service",
        "fleetmule_core.services.agent_digest",
    )
)
requires_agent_digest_core = pytest.mark.skipif(
    not AGENT_DIGEST_IN_CORE,
    reason="fleetmule-core pin predates Molly's digest",
)


#: Whether the installed ``fleetmule-core`` carries the portal-login service —
#: the vault door behind the single-use setup page and the Telegram prompt.
#: Same shape, same module and same reason as the three above, and derived here
#: rather than imported from ``src.api.v1.api`` (which computes the identical
#: check to decide the mount). Importing it would put that module ahead of
#: ``src.core.security`` and ``src.db.models`` in this file's import order,
#: which is load-bearing: doing so fails an OAuth rate-limit test that passes
#: either way when its file is run alone.
PORTAL_LOGIN_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.portal_login_service") is not None
)
requires_portal_login_core = pytest.mark.skipif(
    not PORTAL_LOGIN_IN_CORE,
    reason="fleetmule-core pin predates the portal-login service",
)

#: Whether the installed ``fleetmule-core`` carries a carrier's own
#: screening-vendor account vault (``CarrierScreeningAccount`` /
#: ``screening_account_service`` — StarPoint MVR, tickets 1-3). Same shape as
#: ``PORTAL_LOGIN_IN_CORE`` above, and ``src/api/v1/api.py`` /
#: ``src/services/integrations_hub_service.py`` key their own mount/reporting
#: on the identical check. Delete it with the pin bump past that release.
SCREENING_ACCOUNTS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.screening_account_service")
    is not None
)
requires_screening_accounts_core = pytest.mark.skipif(
    not SCREENING_ACCOUNTS_IN_CORE,
    reason="fleetmule-core pin predates the screening-account vault",
)

#: Whether the installed ``fleetmule-core`` carries ENG-776's acknowledgment
#: rules (dispatch-blocking alerts, the 7-day hide window, re-acknowledging with
#: the last note). Derived here rather than imported from
#: ``src.schemas.compliance`` (``ACK_RULES_IN_CORE``, the identical check) for
#: the same import-order reason as ``ENG809_IN_CORE`` above. Delete both with
#: the pin bump past that release.
ENG776_IN_CORE = hasattr(
    importlib.import_module("fleetmule_core.services.compliance_service"),
    "reacknowledge_alert",
)
requires_eng776_core = pytest.mark.skipif(
    not ENG776_IN_CORE,
    reason="fleetmule-core pin predates ENG-776's acknowledgment rules",
)

#: Whether the installed ``fleetmule-core`` stores the portal-login secrets and
#: the 2FA seed encrypted (ENG-1082): the vault's password column is typed
#: ``EncryptedString``. Not "any ``TypeDecorator``" — SQLModel's plain
#: ``AutoString`` is one. fm-core's ``tests/test_encrypted_columns.py`` pins
#: which columns carry the type. Delete it with the pin bump past that release.
_ENCRYPTED_STRING = getattr(
    importlib.import_module("fleetmule_core.db.encryption"), "EncryptedString", None
)
ENG1082_IN_CORE = _ENCRYPTED_STRING is not None and isinstance(
    importlib.import_module(
        "fleetmule_core.models.credential"
    ).ClientCredential.__table__.c.password.type,
    _ENCRYPTED_STRING,
)
requires_eng1082_core = pytest.mark.skipif(
    not ENG1082_IN_CORE,
    reason="fleetmule-core pin predates ENG-1082's encrypted columns",
)

#: Whether the installed ``fleetmule-core`` carries the driver record merge
#: (``driver_merge_service`` — the duplicate banner's merge button).
#: ``src/api/v1/api.py`` mounts the merge routes on the identical check.
#: Delete it with the pin bump past that release.
DRIVER_MERGE_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.driver_merge_service") is not None
)
requires_driver_merge_core = pytest.mark.skipif(
    not DRIVER_MERGE_IN_CORE,
    reason="fleetmule-core pin predates the driver record merge",
)

#: Whether the installed ``fleetmule-core`` carries inspection link
#: acknowledgement. It adds no module, so this is keyed on the function, as
#: ``INSPECTION_LINK_ACK_IN_CORE`` in ``endpoints/compliance.py`` is (derived
#: here rather than imported, for the import-order reason above). Delete both
#: with the pin bump past that release.
INSPECTION_LINK_ACK_IN_CORE = hasattr(
    importlib.import_module("fleetmule_core.services.fleet_service"),
    "set_inspection_link_acknowledgement",
)
requires_inspection_link_ack_core = pytest.mark.skipif(
    not INSPECTION_LINK_ACK_IN_CORE,
    reason="fleetmule-core pin predates inspection link acknowledgement",
)


def telegram_send_outcome(
    *, delivered: bool = True, status_code: int | None = None, kind=None, reason=None
):
    """Build what ``send_message(return_outcome=True)`` returns.

    Every caller in this repo that can act on a failure passes
    ``return_outcome=True``, so a double handing back a bare ``True``/``False``
    is a shape the producer never sends — and one the code reads attributes
    off. Prefer the named builders below; this is the one that knows how
    to spell an outcome.
    """
    from fleetmule_core.services.telegram_share_service import TelegramSendOutcome

    if status_code is None:
        status_code = 200 if delivered else 400
    return TelegramSendOutcome(
        delivered=delivered, status_code=status_code, kind=kind, reason=reason
    )


def telegram_delivered():
    """Telegram accepted the message."""
    return telegram_send_outcome(delivered=True, status_code=200)


def telegram_transient_failure():
    """A 5xx — the one failure worth sending again."""
    from fleetmule_core.services.telegram_share_service import TelegramFailureKind

    return telegram_send_outcome(
        delivered=False, status_code=502, kind=TelegramFailureKind.transient
    )


def telegram_message_refused():
    """A 4xx about the message itself. Never worth retrying, never a dead chat."""
    from fleetmule_core.services.telegram_share_service import TelegramFailureKind

    return telegram_send_outcome(
        delivered=False, status_code=400, kind=TelegramFailureKind.rejected
    )


def telegram_dead_chat(reason=None):
    """A 403 for a chat that is gone."""
    from fleetmule_core.constants.telegram import TelegramDisconnectReason
    from fleetmule_core.services.telegram_share_service import TelegramFailureKind

    return telegram_send_outcome(
        delivered=False,
        status_code=403,
        kind=TelegramFailureKind.chat_unreachable,
        reason=reason or TelegramDisconnectReason.user_deactivated,
    )


@pytest.fixture(scope="session")
def test_settings():
    old_env = dict(os.environ)

    os.environ["APP_ENV"] = "test"
    os.environ["APP_DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
    os.environ["APP_DEBUG"] = "false"
    os.environ["APP_DEBUG_MOCK_EMAIL_SERVICE"] = "true"
    os.environ["APP_DEBUG_MOCK_SMS_SERVICE"] = "true"
    # UnifiedChat routes 404 via require_unifiedchat_enabled when this is off.
    # Local .env sets it, but CI runs without a .env, so force-enable here.
    os.environ["APP_UNIFIEDCHAT_ENABLED"] = "true"
    # Same story for the self-service password-reset flow.
    os.environ["APP_PASSWORD_RESET_ENABLED"] = "true"
    # Subscription routes 404 via require_subscription_enabled when off; the
    # subscription/onboarding tests assume the feature is on, so force-enable.
    os.environ["APP_SUBSCRIPTION_ENABLED"] = "true"
    # Molly Autopilot's platform switch ships off (a deploy must not start
    # metering model calls on every carrier's inbox). The autopilot tests are
    # about what happens once somebody has turned it on, so force-enable here;
    # the tests that cover the switch itself flip it back off explicitly.
    os.environ["APP_AUTOPILOT_ENABLED"] = "true"
    # Use a proper 32-byte test secret key to avoid JWT warnings
    os.environ["APP_SECRET_KEY"] = (
        "test-secret-key-32-bytes-minimum-length-1234567890abcdef"
    )
    # Provide a valid Fernet key for encryption tests
    os.environ["APP_ENCRYPTION_KEY"] = "VuJ6W_LBvpPNDEKMirRiq2hjvj4bHsYEbToS-wIOOO4="

    get_settings.cache_clear()

    settings = get_settings()

    yield settings

    os.environ.clear()
    os.environ.update(old_env)
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _mock_celery_send_task(monkeypatch):
    """Prevent Celery tasks from trying to connect to Redis in tests.

    Without this, any code path that calls celery.current_app.send_task()
    (e.g. notification fan-out, scheduled task triggers) hangs for 100-300+
    seconds retrying the Redis connection.
    """
    import celery

    monkeypatch.setattr(celery.current_app, "send_task", lambda *a, **kw: None)


@pytest.fixture
def broker_dispatch_inline(monkeypatch):
    """Run ``dispatch_off_request`` jobs on the calling thread.

    Production hands the enqueue to a background pool so a slow broker never
    holds the response; a test that patches the task and asserts ``.delay``
    right after the request would race that pool (and the patch is gone by
    the time the worker thread runs). Opt in with
    ``@pytest.mark.usefixtures("broker_dispatch_inline")`` and only where the
    task is patched: an unpatched ``.delay`` would reach for Redis inline.
    """
    from src.utils import broker_dispatch

    class _InlineExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    monkeypatch.setattr(broker_dispatch, "_executor", _InlineExecutor())


@pytest.fixture(autouse=True)
def broker_dispatch_noop(monkeypatch):
    """Keep post-save dispatches off the broker unless a test opts in.

    An unpatched ``.delay`` behind ``dispatch_off_request`` opens a real Redis
    connection from a background thread, and the suite has no broker. Tests
    that assert on the enqueue request ``broker_dispatch_inline`` (which
    replaces this after it, as it is requested explicitly).
    """
    from src.utils import broker_dispatch

    class _NoopExecutor:
        def submit(self, fn, *args, **kwargs):
            return None

    monkeypatch.setattr(broker_dispatch, "_executor", _NoopExecutor())


@pytest.fixture
def google_email_oauth_app(monkeypatch, test_settings):
    """Register a platform Google OAuth app for the duration of one test.

    Shared by the unit and integration suites for the one-click mailbox
    connection. ``test_settings`` is session-scoped, so the mutation must be
    undone — monkeypatch restores each attribute at teardown, which matters
    because a leaked client id would make "no provider configured" assertions
    in other tests pass or fail depending on ordering.
    """
    from pydantic import SecretStr

    cfg = test_settings.unifiedchat.email_oauth
    monkeypatch.setattr(cfg, "google_client_id", "test-client-id")
    monkeypatch.setattr(cfg, "google_client_secret", SecretStr("test-client-secret"))
    monkeypatch.setattr(test_settings, "API_BASE_URL", "https://api.example.com")
    return cfg


@pytest.fixture(scope="function", autouse=True)
def mock_get_settings(test_settings):
    """Patch get_settings() globally so all code uses test settings.

    Patches fleetmule-api's ``src.settings.get_settings`` and clears
    fleetmule-core's ``get_settings`` lru_cache so core code re-reads
    from the test environment variables set by the ``test_settings`` fixture.
    Also patches ``fleetmule_core.integrations.email.base.settings`` when that
    module-level attribute exists, for compatibility with both old and new core.
    """
    import importlib

    import fleetmule_core.settings

    import src.core.security
    import src.settings

    original_get_settings = src.settings.get_settings

    # Patch all modules that capture get_settings() at import time
    src.settings.get_settings = lambda: test_settings
    src.core.security.settings = test_settings

    # Clear core's lru_cache so it picks up the test env vars (e.g.
    # APP_DEBUG_MOCK_EMAIL_SERVICE, APP_DATABASE_URL set by test_settings).
    fleetmule_core.settings.get_settings.cache_clear()

    # Reset the encryption service singleton so it re-initialises from test
    # settings (which include APP_ENCRYPTION_KEY).
    import fleetmule_core.db.encryption as _enc_mod

    _enc_mod._encryption_service = None

    # fleetmule_core.integrations.email.base may or may not have a module-level
    # ``settings`` attribute depending on the installed core version.  Patch it
    # only when it exists so tests work across both old and new core releases.
    email_base = importlib.import_module("fleetmule_core.integrations.email.base")
    original_email_settings = getattr(email_base, "settings", None)
    if original_email_settings is not None:
        email_base.settings = test_settings

    yield

    # Restore originals
    src.settings.get_settings = original_get_settings
    src.core.security.settings = original_get_settings()
    fleetmule_core.settings.get_settings.cache_clear()
    if original_email_settings is not None:
        email_base.settings = original_email_settings


@pytest_asyncio.fixture(scope="session")
async def engine(test_settings: Settings):
    """Create the engine once for the entire test session."""
    engine = create_async_engine(
        test_settings.DATABASE_URL, connect_args={"check_same_thread": False}
    )

    # pysqlite's legacy transaction handling never emits BEGIN itself, so a
    # SAVEPOINT (what the ``db`` fixture's ``create_savepoint`` mode relies on)
    # is not honoured and a session rollback ends up escaping the test's outer
    # transaction. The documented workaround: take transaction control away
    # from the driver and emit BEGIN ourselves.
    @event.listens_for(engine.sync_engine, "connect")
    def _sqlite_disable_driver_transactions(dbapi_connection, _record):
        dbapi_connection.isolation_level = None

    @event.listens_for(engine.sync_engine, "begin")
    def _sqlite_emit_begin(conn):
        conn.exec_driver_sql("BEGIN")

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    # Seed RBAC v2 two-tier data (system roles, carrier roles, permissions)
    # once for the session so that admin_user / super_admin_user fixtures
    # work against the authoritative tables.  Runs OUTSIDE the per-test
    # transaction so the seeded data persists.
    async with AsyncSession(bind=engine, expire_on_commit=False) as seed_session:
        await seed_rbac_v2(seed_session)

    yield engine

    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def db(engine: AsyncEngine):
    """Provides a transactional scope for each test."""
    async with engine.connect() as connection:
        transaction = await connection.begin()

        # "create_savepoint": the session's own commit()/rollback() only
        # release or roll back a SAVEPOINT inside the outer transaction. With
        # the default mode a session.rollback() (production code does one before
        # recording an order failure) ends the *outer* transaction, the next
        # commit() then persists for real into the shared in-memory SQLite, and
        # the rows leak into whatever test runs next.
        async_session = AsyncSession(
            bind=connection,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )

        yield async_session

        await async_session.close()
        await transaction.rollback()


class _InMemoryLoginThrottleRedis:
    """Just enough Redis for ``src.services.login_throttle``.

    Time does not pass: a TTL stays what it was set to. ``eval`` runs the one
    script that module sends — INCR, EXPIRE on the first count or on a key
    without an expiry, return ``[count, ttl]`` — rather than interpreting Lua.
    """

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    async def eval(self, script, numkeys, key, window):
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] == 1 or key not in self.ttls:
            self.ttls[key] = int(window)
        return [self.counts[key], self.ttls[key]]

    async def delete(self, key):
        self.counts.pop(key, None)
        self.ttls.pop(key, None)


@pytest.fixture(autouse=True)
def login_throttle_store():
    """Keep the sign-in attempt counter off any Redis the developer has running.

    Same reason as ``_no_real_portal_claims`` below: real keys outlive the
    test, and a run that failed ten logins for ``test@example.com`` would lock
    that address for the next quarter hour of runs. Yields the store so a test
    can read or seed the counts.
    """
    store = _InMemoryLoginThrottleRedis()
    with patch("src.services.login_throttle._redis", return_value=store):
        yield store


class _InMemoryReplayRedis:
    """Just enough Redis for ``src.utils.webhook_replay``: SET NX and DELETE."""

    def __init__(self) -> None:
        self.keys: set[str] = set()

    async def set(self, key, value, nx=False, ex=None):
        if nx and key in self.keys:
            return None
        self.keys.add(key)
        return True

    async def delete(self, key):
        self.keys.discard(key)


@pytest.fixture(autouse=True)
def webhook_replay_store():
    """Keep webhook delivery claims off any Redis the developer has running.

    A claim lives a week, so a real key would make the next run's identical
    test delivery a "repeat" and process nothing. Yields the store so a test
    can read the claims.
    """
    store = _InMemoryReplayRedis()
    with patch("src.utils.webhook_replay._redis", return_value=store):
        yield store


@pytest.fixture(autouse=True)
def _no_real_portal_claims():
    """Keep the permit portal claims off any Redis the developer has running.

    ``claim_enrollment`` reads ``fleetmule_core``'s own settings, whose
    ``REDIS_URL`` defaults to ``redis://localhost:6379/0`` — so on a machine
    with Redis up the claim writes real keys with a one-hour TTL. Those outlive
    the test that made them and even the whole run, so an enrollment test
    passes once and then 409s for the next hour, and unrelated tests that
    happen to reuse carrier/vehicle id 1 poison each other.

    The pre-existing cancellation claim (`_claim_cancellation`) has exactly the
    same problem and is covered here too: its 480s TTL is why the
    remove-vehicle tests have been flaky, passing or 409-ing depending on how
    long ago the suite last ran.

    Granting by default matches the production fallback for an unreachable
    Redis. Tests that are *about* a guard patch its target themselves
    (`src.api.v1.endpoints.permit_portal.claim_enrollment`), and a patch applied
    inside the test wins over this one.
    """
    with (
        patch(
            "src.api.v1.endpoints.permit_portal.claim_enrollment",
            AsyncMock(return_value=True),
        ),
        patch(
            "src.api.v1.endpoints.permit_portal._claim_cancellation",
            AsyncMock(return_value=True),
        ),
        patch(
            "src.api.v1.endpoints.permit_portal._release_cancellation_claim",
            AsyncMock(),
        ),
        patch(
            "fleetmule_core.services.permit_enrollment_service.claim_enrollment",
            AsyncMock(return_value=True),
        ),
        patch(
            "fleetmule_core.services.permit_enrollment_service."
            "release_enrollment_claim",
            AsyncMock(),
        ),
    ):
        yield


@pytest.fixture(autouse=True)
def _no_real_medstop_session_cache(monkeypatch):
    """Keep MedStop session-cache eviction off the network.

    ``REDIS_URL`` defaults to ``redis://localhost:6379/0``, so saving MedStop
    credentials built a real Redis client and awaited ``DELETE`` against it.
    With no Redis that is redis-py's connect-retry loop (~20 s per request
    here), and across the screening suite it pushed the ``integration-q-z`` CI
    shard past its timeout. No cache is the production fallback when Redis is
    not configured. Tests about eviction patch ``_invalidate_medstop_session``
    themselves.
    """
    monkeypatch.setattr(
        "src.api.medstop.helpers.medstop_session_cache_from_settings",
        lambda settings: None,
    )


@pytest_asyncio.fixture(scope="function")
async def client(db: AsyncSession):
    """
    Async Test client with DB override.
    'db' is the AsyncSession from your previous fixture.
    """
    from unittest.mock import AsyncMock

    from src.api.deps import get_uc_dispatcher

    async def override_get_db():
        yield db

    # The lifespan startup wires app.state.unifiedchat_dispatcher; under
    # ASGITransport it doesn't run, so endpoints depending on
    # get_uc_dispatcher would raise AttributeError. Give them a no-op mock
    # by default. Tests that need to assert dispatch calls can re-override
    # this in their own fixture (see tests/integration/test_uc_conversations.py).
    async def override_get_uc_dispatcher():
        return AsyncMock()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_dispatcher] = override_get_uc_dispatcher

    # Set the readiness gate so /health returns 200 in tests (the lifespan
    # startup sequence doesn't run under ASGITransport).
    import src.main as _main_mod

    _main_mod._ready = True

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac

    _main_mod._ready = False
    app.dependency_overrides.clear()


@pytest.fixture
def sample_user():
    """Reusable test data."""
    return {"email": "test@example.com", "first_name": "Test"}


@pytest_asyncio.fixture
async def test_user(db: AsyncSession):
    """Create a test user for authentication tests"""
    user = User(
        email="testuser@example.com",
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("test_password_123"),
        role=SystemRoleEnum.manager,
        is_active=True,
    )
    await user.save(db)
    return user


@pytest_asyncio.fixture
async def admin_user(db: AsyncSession):
    """Create a test admin user.

    Under RBAC v2 the system role is stored directly on ``users.system_role``
    (mapped to ``User.role``).  No junction row is needed.
    """
    admin = User(
        email="admin@example.com",
        first_name="Admin",
        last_name="User",
        hashed_password=get_password_hash("admin_password_123"),
        role=SystemRoleEnum.admin,
        is_active=True,
    )
    await admin.save(db)
    return admin


@pytest_asyncio.fixture
async def super_admin_user(db: AsyncSession):
    """Create a test super admin user.

    Under RBAC v2 the system role is stored directly on ``users.system_role``
    (mapped to ``User.role``).  No junction row is needed.
    """
    super_admin = User(
        email="superadmin@example.com",
        first_name="Super",
        last_name="Admin",
        hashed_password=get_password_hash("super_admin_123"),
        role=SystemRoleEnum.super_admin,
        is_active=True,
    )
    await super_admin.save(db)
    return super_admin


@pytest.fixture
def test_token(test_user) -> str:
    """Generate a valid JWT token for test user"""
    from src.core.security import create_access_token

    return create_access_token(subject=test_user.id, expires_delta=timedelta(hours=24))


@pytest.fixture
def admin_token(admin_user) -> str:
    """Generate a valid JWT token for admin user"""
    from src.core.security import create_access_token

    return create_access_token(subject=admin_user.id, expires_delta=timedelta(hours=24))


@pytest.fixture
def super_admin_token(super_admin_user) -> str:
    """Generate a valid JWT token for super admin user"""
    from src.core.security import create_access_token

    return create_access_token(
        subject=super_admin_user.id, expires_delta=timedelta(hours=24)
    )


async def give_carrier_access(db, user: User, carrier: Client) -> None:
    """Give a user full carrier access (membership + carrier_owner role).

    Under RBAC v2 all users — including super_admin and admin — must hold an
    explicit ``user_carrier_roles`` row to pass ``require_carrier_permission``
    and ``get_client`` / ``get_carrier`` checks.  Call this helper in test
    setup whenever an admin or any user needs to interact with a carrier.

    Also sets ``carrier.owner_id = user.id`` (RBV2.9 — single-carrier-owner):
    billing resolution (``balance_service.resolve_billing_owner``) and
    delinquency now read ``carriers.owner_id`` directly rather than deriving
    the owner from ``carrier_owner`` role rows, so tests that expect this user
    to be the billing owner need it set explicitly.

    Note: ``owner_id`` is only set when it is currently ``None``. Calling this
    helper a second time for a different user on the same carrier will NOT
    silently reassign ownership (that would be a last-writer-wins bug) —
    tests that need to move ownership between users must do so explicitly
    (e.g. via the transfer-ownership endpoint or by setting
    ``carrier.owner_id`` directly).
    """
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    if carrier.owner_id is None:
        carrier.owner_id = user.id
        await carrier.save(db)


@pytest.fixture
def mock_s3(test_settings):
    """Start a moto S3 mock and create the required bucket(s).

    Yields a boto3 S3 client connected to the mock backend.  Consume this
    fixture in any test that exercises code paths that call the real S3
    service rather than patching it with MagicMock.
    """
    bucket_name = getattr(test_settings, "S3_BUCKET_NAME", "fleetmule-test-bucket")

    with mock_aws():
        # Moto requires valid-looking AWS credentials even for the mock backend.
        os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
        os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

        s3_client = boto3.client("s3", region_name="us-east-1")
        s3_client.create_bucket(Bucket=bucket_name)
        yield s3_client


# **Test structure:**
# ```
# tests/
# ├── conftest.py           # Shared fixtures
# ├── test_settings.py      # Test settings loading
# ├── unit/
# │   ├── __init__.py
# │   ├── test_models.py
# │   └── test_utils.py
# ├── integration/
# │   ├── __init__.py
# │   ├── test_api.py
# │   └── test_database.py
# └── e2e/
#     ├── __init__.py
#     └── test_workflows.py


# ---------------------------------------------------------------------------
# Pin-window markers
# ---------------------------------------------------------------------------
#
# This repo lands code before the ``fleetmule-core`` release it needs — that is
# the protocol — so for a window ``main`` runs against a core without the new
# enum members, models and helpers. Code guards for it; tests have to as well,
# or the suite reports a deploy that is working exactly as designed as dozens
# of failures and buries whatever else broke.
#
# Defined once here rather than as a ``skipif`` at each site: the condition is
# a fact about the deploy, not about any one test, and a copy per file is a
# copy to update when the pin moves.


def _core_has(module: str, name: str | None = None) -> bool:
    import importlib
    import importlib.util

    if importlib.util.find_spec(module) is None:
        return False
    if name is None:
        return True
    return hasattr(importlib.import_module(module), name)


requires_event_agents = pytest.mark.skipif(
    not _core_has("fleetmule_core.models.scheduled_task", "ScheduledTaskType")
    or not hasattr(
        __import__(
            "fleetmule_core.models.scheduled_task", fromlist=["ScheduledTaskType"]
        ).ScheduledTaskType,
        "event_agent",
    ),
    reason="fleetmule-core pin predates the event_agent scheduled-task type",
)

requires_domain_events = pytest.mark.skipif(
    not _core_has("fleetmule_core.models.domain_event"),
    reason="fleetmule-core pin predates the domain-event outbox",
)


@pytest.fixture(autouse=True)
def _reset_telemetry_state():
    """init_telemetry records the process service name globally (a worker
    signal handler under test would otherwise leak ``fm-worker`` into later
    configure_agents assertions)."""
    import src.telemetry as telemetry

    telemetry._reset_for_tests()
    yield
    telemetry._reset_for_tests()
