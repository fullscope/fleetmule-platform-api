from datetime import UTC, date, datetime, timedelta

import structlog
from fleetmule_core.constants.required_documents import new_carrier_settings
from fleetmule_core.models.application import ApplicationSignature
from fleetmule_core.models.candidate import (
    CandidateActivity,
    CandidateChecklist,
    CandidateChecklistStatus,
    FlagStatus,
    FlagType,
    HiringFlag,
)
from fleetmule_core.models.carrier import (
    Activity,
    AlertSeverity,
    UserClientMembership,
)
from fleetmule_core.models.carrier import (
    Carrier as Client,
)
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    DriverType,
    HiringSource,
    Vehicle,
    VehicleAssignment,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.models.driver_application import (
    Accident,
    AddressHistory,
    DriverApplication,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignArtifact,
    EsignArtifactType,
    EsignCategory,
    EsignEvent,
    EsignEventType,
    EsignSigner,
    EsignSignerRole,
    EsignSignerStatus,
    EsignStatus,
    EsignTemplate,
)
from fleetmule_core.models.user import SystemRoleEnum, User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import generate_password, get_password_hash
from src.db.crud.user import find_user_by_email
from src.utils.email_address import normalize_email

logger = structlog.get_logger()

# Minimal valid PDF (≈370 bytes) used as a placeholder for every seed
# EntityDocumentFile.  Without this the seeder produced phantom rows — a
# DB record with an s3_key that never resolved — which made the document
# download endpoint return a "successful" presigned URL that then 404'd
# against S3.  The Telegram bot surfaced that 404 as an opaque "URLs
# expired" error and the agent hallucinated that seed files "may not be
# physically stored in the S3 bucket."  They weren't — because nothing
# ever put them there.  Now they are.
_SEED_PLACEHOLDER_PDF: bytes = (
    b"%PDF-1.4\n"
    b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
    b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
    b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
    b"endobj\n"
    b"5 0 obj\n<< /Length 63 >>\nstream\n"
    b"BT /F1 12 Tf 72 720 Td (Fleetmule seed placeholder document) Tj ET\n"
    b"endstream\nendobj\n"
    b"xref\n0 6\n"
    b"0000000000 65535 f \n"
    b"0000000009 00000 n \n"
    b"0000000058 00000 n \n"
    b"0000000115 00000 n \n"
    b"0000000233 00000 n \n"
    b"0000000298 00000 n \n"
    b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n411\n%%EOF\n"
)


def _upload_seed_placeholder(
    s3_key: str, content_type: str = "application/pdf"
) -> bool:
    """Upload a tiny placeholder PDF to ``s3_key`` so seed download paths work.

    Blocking boto3 call — the seeder runs once at startup behind the
    ``DEBUG_SEED_DEV_DUMMY_DATA`` flag, so blocking the event loop for a
    few hundred tiny PUTs during dev bootstrap is acceptable.  Failures
    are swallowed and logged (never raised) because:

    - Local dev often has no S3 / MinIO wired up at all, in which case
      the seeder should still produce DB rows; the download endpoint's
      new 410 Gone path handles missing keys gracefully.
    - A flaky single upload shouldn't tear down the entire seed pass.

    Returns True on success, False otherwise (caller ignores the result).
    """
    try:
        from fleetmule_core.integrations.s3 import get_s3_service  # noqa: PLC0415

        s3 = get_s3_service()
        return s3.upload_file(_SEED_PLACEHOLDER_PDF, s3_key, content_type)
    except Exception as exc:
        logger.warning(
            "seed_placeholder_upload_failed",
            s3_key=s3_key,
            error=str(exc),
        )
        return False


# Name generation pools for realistic seed data
FIRST_NAMES = [
    "James",
    "Mary",
    "Robert",
    "Patricia",
    "Michael",
    "Jennifer",
    "William",
    "Linda",
    "David",
    "Barbara",
    "Richard",
    "Elizabeth",
    "Joseph",
    "Susan",
    "Thomas",
    "Jessica",
    "Christopher",
    "Karen",
    "Daniel",
    "Nancy",
    "Matthew",
    "Betty",
    "Anthony",
    "Sandra",
    "Donald",
    "Ashley",
    "Mark",
    "Kimberly",
    "Steven",
    "Donna",
    "Paul",
    "Carol",
    "Andrew",
    "Michelle",
    "Joshua",
    "Dorothy",
    "Kevin",
    "Margaret",
    "Brian",
    "Amanda",
]

LAST_NAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
    "Lee",
    "Perez",
    "Thompson",
    "White",
    "Harris",
    "Sanchez",
    "Clark",
    "Ramirez",
    "Lewis",
    "Robinson",
    "Young",
    "Allen",
    "King",
    "Wright",
    "Scott",
    "Torres",
    "Peterson",
    "Phillips",
    "Campbell",
    "Parker",
]

VEHICLE_MAKES = [
    ("Freightliner", "Cascadia"),
    ("Kenworth", "T680"),
    ("Peterbilt", "579"),
    ("Volvo", "VNL"),
    ("Mack", "Anthem"),
]

TRAILER_MAKES = [
    ("Great Dane", "Dry Van"),
    ("Wabash", "Dry Van"),
    ("Utility", "Dry Van"),
    ("Stoughton", "Flatbed"),
    ("Hyster", "Refrigerated"),
]

EMPLOYERS = [
    ("Werner Enterprises", "Omaha", "NE", "402-555-0100"),
    ("Swift Transportation", "Phoenix", "AZ", "602-555-0200"),
    ("Schneider National", "Green Bay", "WI", "920-555-0300"),
    ("J.B. Hunt", "Lowell", "AR", "479-555-0400"),
    ("XPO Logistics", "Greenwich", "CT", "203-555-0500"),
    ("FedEx Freight", "Memphis", "TN", "901-555-0600"),
    ("Old Dominion", "Thomasville", "NC", "336-555-0700"),
    ("Estes Express", "Richmond", "VA", "804-555-0800"),
]

DOCUMENT_TYPES = [
    ("CDL", "driver"),
    ("Medical Card", "driver"),
    ("MVR Report", "driver"),
    ("Drug Test Result", "driver"),
    ("Vehicle Registration", "vehicle"),
    ("Insurance Certificate", "vehicle"),
    ("Annual Inspection", "vehicle"),
]

ESIGN_TEMPLATES_DATA = [
    (
        "Driver Employment Agreement",
        EsignCategory.contract,
        "Standard employment contract for company drivers",
    ),
    (
        "Safety Policy Acknowledgment",
        EsignCategory.safety,
        "Annual safety policy acknowledgment form",
    ),
    (
        "Onboarding Packet",
        EsignCategory.onboarding,
        "New driver onboarding documentation",
    ),
]


async def ensure_initial_admin(db: AsyncSession, email: str) -> None:
    """Ensure a super_admin user exists for the given email. Idempotent.

    The account is created with a password nobody knows. Its owner signs in with
    Google or chooses a password through "Forgot password". Nothing prints the
    password: stdout reaches CloudWatch like every other stream, so a printed one
    stayed readable there for as long as the account kept it (ENG-1069).
    """
    from src.core.security import unusable_password_hash

    email = normalize_email(email)
    existing = await find_user_by_email(db, email)
    if existing:
        logger.info("initial_admin_exists", email=email)
        return

    user = User(
        email=email,
        first_name="Admin",
        last_name="",
        role=SystemRoleEnum.super_admin,
        hashed_password=unusable_password_hash(),
        is_active=True,
    )
    db.add(user)
    await db.flush()
    await db.refresh(user)
    await db.commit()

    logger.info(
        "initial_admin_created",
        email=email,
        sign_in="Google, or choose a password through Forgot password",
    )


async def ensure_system_automations_for_existing_carriers(db: AsyncSession) -> None:
    """Backfill/normalize the system ScheduledTask rows (compliance scan,
    FMCSA auto-sync, Document Analysis, Daily Brief, and one compliance
    reminder per shipped preset) for every existing carrier.

    Idempotent — ``seed_system_automations`` creates any missing row and
    normalizes an existing one (cadence, name, forced-active status unless
    the carrier's ``system_automations_pausable`` flag is set). The Daily
    Brief and the compliance reminders are the rows this does not normalize
    back to active: they are seeded paused and left however the carrier last
    set them, because they send recurring messages to people. This backfill is
    how existing carriers get those rows at all, so their setup routes have
    something to switch. Runs on
    every startup so carriers created before this automation policy shipped
    (and carriers created before ALERT-1, when only ``document_ai_backfill``
    was backfilled) converge without a manual migration step. A single
    carrier's failure is logged and does not abort the rest of the loop.
    """
    from src.services.system_automations import seed_system_automations

    result = await db.exec(
        select(Client.id, Client.settings).where(Client.deleted_at.is_(None))
    )
    carriers = list(result.all())
    ok_count = 0
    for carrier_id, carrier_settings in carriers:
        try:
            pausable = bool((carrier_settings or {}).get("system_automations_pausable"))
            await seed_system_automations(db, carrier_id, pausable=pausable)
            # Commit per-carrier: a bad carrier's rollback must not discard
            # prior carriers' already-flushed-but-uncommitted normalization
            # (a single trailing commit after the loop meant one failure
            # wiped everyone processed before it).
            await db.commit()
            ok_count += 1
        except Exception:
            await db.rollback()
            logger.warning(
                "system_automations_backfill_failed",
                carrier_id=carrier_id,
                exc_info=True,
            )
    logger.info(
        "system_automations_backfill_complete",
        carrier_count=len(carriers),
        ok_count=ok_count,
    )


async def seed_dev_data(db: AsyncSession) -> None:
    """
    Seeds the database with initial development data (Users, Clients, Drivers).
    Idempotent: checks if entities exist before creating.
    """
    from src.settings import get_settings

    # The seeded accounts' passwords are printed below, so they exist only
    # where nobody but a developer signs in: never a deployed environment.
    env = get_settings().ENV
    if env not in ("dev", "test"):
        logger.warning(
            "seed_dev_data_blocked",
            reason=f"Refusing to seed dummy data in ENV={env}",
        )
        return

    logger.info("seed_data_start")

    # Ensure RBAC roles/permissions exist first
    from fleetmule_core.rbac.seed import seed_rbac_v2

    await seed_rbac_v2(db)

    # 1. Create Users
    # Passwords are generated fresh on first seed; printed to stdout so developers
    # can log in. They are intentionally NOT written to the structured log to avoid
    # credentials leaking into log aggregators (CloudWatch, Datadog, etc.).
    users_data = [
        {
            "email": "admin@localhost.com",
            "first_name": "SuperAdmin",
            "last_name": "Localhost",
            "role": UserRole.super_admin,
            "password": generate_password(),
        },
        {
            "email": "super@fleetmule.com",
            "first_name": "Super",
            "last_name": "Admin",
            "role": UserRole.super_admin,
            "password": generate_password(),
        },
        {
            "email": "admin@fleetmule.com",
            "first_name": "System",
            "last_name": "Admin",
            "role": UserRole.admin,
            "password": generate_password(),
        },
        {
            "email": "manager@example.com",
            "first_name": "Mike",
            "last_name": "Manager",
            "role": UserRole.manager,
            "password": generate_password(),
        },
        {
            "email": "recruiter@example.com",
            "first_name": "Rachel",
            "last_name": "Recruiter",
            "role": UserRole.recruiter,
            "password": generate_password(),
        },
        {
            "email": "client@example.com",
            "first_name": "Chris",
            "last_name": "Client",
            "role": UserRole.client,
            "password": generate_password(),
        },
        {
            "email": "dev@fleetmule.com",
            "first_name": "Dev",
            "last_name": "User",
            "role": UserRole.super_admin,
            "password": generate_password(),
        },
    ]

    created_users = {}

    # First, fetch existing users to avoid re-creation
    existing_users_res = await db.exec(
        select(User).where(User.email.in_([u["email"] for u in users_data]))
    )
    existing_users = {u.email: u for u in existing_users_res.all()}

    for user_data in users_data:
        email = user_data["email"]
        if email in existing_users:
            created_users[email] = existing_users[email]
            logger.info("seed_user_exists", email=email)
            continue

        password = user_data.pop("password")
        role_key = user_data.pop("role").value
        user = User(
            **user_data,
            hashed_password=get_password_hash(password),
            is_active=True,
            role=SystemRoleEnum(role_key)
            if role_key in SystemRoleEnum.__members__
            else SystemRoleEnum.user,
        )
        db.add(user)
        await db.flush()
        await db.refresh(user)

        created_users[email] = user
        logger.info("seed_user_created", email=user.email, role=role_key)
        print(
            f"[DEV SEED] Created user {user.email} ({role_key}) — password: {password}"
        )  # noqa: T201

    # 2. Create Clients (4 total)
    clients_data = [
        {
            "name": "Acme Logistics",
            "usdot_number": "1234567",
            "mc_number": "MC123456",
            "address": "123 Main St",
            "city": "Springfield",
            "state": "IL",
            "zip_code": "62704",
        },
        {
            "name": "FastTrack Transport",
            "usdot_number": "7654321",
            "mc_number": "MC654321",
            "address": "456 Oak Ave",
            "city": "Columbus",
            "state": "OH",
            "zip_code": "43215",
        },
        {
            "name": "Rocky Mountain Freight",
            "usdot_number": "2345678",
            "mc_number": "MC234567",
            "address": "789 Mountain Rd",
            "city": "Denver",
            "state": "CO",
            "zip_code": "80202",
        },
        {
            "name": "Southern Star Carriers",
            "usdot_number": "3456789",
            "mc_number": "MC345678",
            "address": "321 Star Ave",
            "city": "Dallas",
            "state": "TX",
            "zip_code": "75201",
        },
    ]

    created_clients = {}

    existing_clients_res = await db.exec(
        select(Client).where(Client.name.in_([c["name"] for c in clients_data]))
    )
    existing_clients = {c.name: c for c in existing_clients_res.all()}

    for client_data in clients_data:
        name = client_data["name"]
        if name in existing_clients:
            created_clients[name] = existing_clients[name]
            logger.info("seed_client_exists", name=name)
            continue

        client = Client(**client_data, settings=new_carrier_settings())
        db.add(client)
        await db.flush()
        await db.refresh(client)
        created_clients[name] = client
        logger.info("seed_client_created", name=client.name)

    # 3. Create User-Client Memberships
    memberships = [
        ("manager@example.com", "Acme Logistics", "full"),
        ("recruiter@example.com", "Acme Logistics", "recruiter"),
        ("client@example.com", "FastTrack Transport", "full"),
        ("dev@fleetmule.com", "Acme Logistics", "full"),
        ("dev@fleetmule.com", "FastTrack Transport", "full"),
        ("dev@fleetmule.com", "Rocky Mountain Freight", "full"),
        ("dev@fleetmule.com", "Southern Star Carriers", "full"),
    ]

    count_memberships = 0
    for email, client_name, scope in memberships:
        user: User = created_users.get(email)
        client = created_clients.get(client_name)
        if not user or not client:
            continue

        # Check existence
        exists_res = await db.exec(
            select(UserClientMembership).where(
                UserClientMembership.user_id == user.id,
                UserClientMembership.client_id == client.id,
            )
        )
        if exists_res.one_or_none():
            continue

        membership = UserClientMembership(
            user_id=user.id,
            client_id=client.id,
            access_scope=scope,
        )
        db.add(membership)
        count_memberships += 1

    logger.info("seed_memberships_created", count=count_memberships)

    # 4. Create Active Drivers (25 per client)
    created_drivers = {}
    check_emails = []
    drivers_data = []

    for client_name in [c["name"] for c in clients_data]:
        for i in range(25):
            first = FIRST_NAMES[i % len(FIRST_NAMES)]
            last = LAST_NAMES[(i + len(FIRST_NAMES)) % len(LAST_NAMES)]
            client_abbr = "".join(word[0].upper() for word in client_name.split())
            email = (
                f"{first.lower()}.{last.lower()}.{client_abbr.lower()}.{i}@example.com"
            )
            drivers_data.append(
                {
                    "first": first,
                    "last": last,
                    "email": email,
                    "client": client_name,
                    "is_candidate": False,
                }
            )
            check_emails.append(email)

    # Check existing drivers to avoid re-creation
    if check_emails:
        existing_drivers_res = await db.exec(
            select(Driver).where(Driver.email.in_(check_emails))
        )
        existing_drivers = {d.email: d for d in existing_drivers_res.all()}
    else:
        existing_drivers = {}

    count_drivers = 0
    for d in drivers_data:
        if d["email"] in existing_drivers:
            created_drivers[d["email"]] = existing_drivers[d["email"]]
            continue

        client: Client = created_clients.get(d["client"])
        if not client:
            continue

        hire_date = datetime.now(UTC) - timedelta(days=(30 + count_drivers % 365))
        driver = Driver(
            first_name=d["first"],
            last_name=d["last"],
            client_id=client.id,
            driver_type=DriverType.company
            if count_drivers % 10 < 7
            else DriverType.owner_operator,
            email=d["email"],
            phone=f"555-{1000 + (count_drivers % 9000)}",
            date_of_hire=hire_date,
            license_number=f"DL{1000000 + count_drivers}",
            license_state="CA",
            license_class="A",
            license_expiry=datetime.now(UTC) + timedelta(days=730),
            status=DriverStatus.active,
        )
        db.add(driver)
        await db.flush()
        created_drivers[d["email"]] = driver
        count_drivers += 1

    logger.info("seed_drivers_created", count=count_drivers)

    # 5. Create Candidate Drivers (5-8 per client in hiring pipeline)
    count_candidates = 0
    for client_name in [c["name"] for c in clients_data]:
        client = created_clients.get(client_name)
        if not client:
            continue

        stages = [
            DriverStatus.lead,
            DriverStatus.screening,
            DriverStatus.background_check,
            DriverStatus.offer,
            DriverStatus.onboarding,
        ]
        for i, stage in enumerate(stages):
            first = FIRST_NAMES[(25 + i) % len(FIRST_NAMES)]
            last = LAST_NAMES[(25 + i + len(FIRST_NAMES)) % len(LAST_NAMES)]
            client_abbr = "".join(word[0].upper() for word in client_name.split())
            email = f"candidate.{i}.{client_abbr.lower()}@example.com"

            # Check if already exists
            existing_candidate_res = await db.exec(
                select(Driver).where(Driver.email == email)
            )
            if existing_candidate_res.one_or_none():
                continue

            candidate = Driver(
                first_name=first,
                last_name=last,
                client_id=client.id,
                driver_type=DriverType.company,
                email=email,
                phone=f"555-{2000 + (count_candidates * 100) % 8000}",
                date_of_birth=date(1985 + (i % 10), 3 + i, 10 + i),
                license_number=f"CDL{3000000 + count_candidates}",
                license_state="OH",
                license_class="A",
                status=stage,
                source=HiringSource.referral if i % 2 == 0 else HiringSource.job_board,
            )
            db.add(candidate)
            await db.flush()
            # Track for DriverApplication seeding (AccuSource / screening smoke).
            created_drivers[email] = candidate

            # Add candidate checklist items
            checklist_items = [
                "application_submitted",
                "background_check",
                "drug_test",
                "document_review",
            ]
            for j, item in enumerate(checklist_items):
                if j <= stages.index(stage):
                    checklist = CandidateChecklist(
                        driver_id=candidate.id,
                        stage=stage.value,
                        item_key=item,
                        status=CandidateChecklistStatus.completed,
                        completed_at=datetime.now(UTC) - timedelta(days=7 - j),
                    )
                    db.add(checklist)
                else:
                    checklist = CandidateChecklist(
                        driver_id=candidate.id,
                        stage=stage.value,
                        item_key=item,
                        status=CandidateChecklistStatus.pending,
                    )
                    db.add(checklist)

            # Add candidate activities
            activity = CandidateActivity(
                driver_id=candidate.id,
                type="stage_change",
                description=f"Moved to {stage.value}",
                actor_id="system",
            )
            db.add(activity)

            # Add hiring flag for some candidates (30%)
            if i % 3 == 0:
                flag = HiringFlag(
                    driver_id=candidate.id,
                    type=FlagType.manual_review if i % 2 == 0 else FlagType.safety,
                    message="Requires manual review before proceeding",
                    status=FlagStatus.open,
                )
                db.add(flag)

            count_candidates += 1

    logger.info("seed_candidates_created", count=count_candidates)

    # 6. Create Vehicles (tractors + trailers per client)
    count_vehicles = 0
    created_vehicles = {}

    for client_idx, client_name in enumerate([c["name"] for c in clients_data]):
        client = created_clients.get(client_name)
        if not client:
            continue

        client_abbr = "".join(word[0].upper() for word in client_name.split())

        # Create tractors (10 per client)
        for i in range(10):
            unit_number = f"T-{client_abbr}-{1000 + i}"

            # Check if exists
            existing_vehicle_res = await db.exec(
                select(Vehicle).where(Vehicle.unit_number == unit_number)
            )
            if existing_vehicle_res.one_or_none():
                continue

            make, model = VEHICLE_MAKES[i % len(VEHICLE_MAKES)]
            vehicle = Vehicle(
                client_id=client.id,
                unit_number=unit_number,
                make=make,
                model=model,
                year=2019 + (i % 6),
                type=VehicleType.tractor,
                status=VehicleStatus.active,
                color="White",
                vin=f"1HGBH41JXMN{100000 + client_idx * 100 + i}",
                license_plate=f"{client_abbr}T{100 + i}",
                license_plate_state="CA",
            )
            db.add(vehicle)
            await db.flush()
            created_vehicles[unit_number] = vehicle
            count_vehicles += 1

        # Create trailers (5 per client)
        for i in range(5):
            unit_number = f"TR-{client_abbr}-{500 + i}"

            # Check if exists
            existing_trailer_res = await db.exec(
                select(Vehicle).where(Vehicle.unit_number == unit_number)
            )
            if existing_trailer_res.one_or_none():
                continue

            make, model = TRAILER_MAKES[i % len(TRAILER_MAKES)]
            trailer = Vehicle(
                client_id=client.id,
                unit_number=unit_number,
                make=make,
                model=model,
                type=VehicleType.trailer,
                status=VehicleStatus.active,
                color="White",
                license_plate=f"{client_abbr}T{500 + i}",
                license_plate_state="CA",
            )
            db.add(trailer)
            await db.flush()
            created_vehicles[unit_number] = trailer
            count_vehicles += 1

    logger.info("seed_vehicles_created", count=count_vehicles)

    # 7. Create Vehicle Assignments (link active drivers to tractors)
    count_assignments = 0
    for _email, driver in created_drivers.items():
        if driver.status != DriverStatus.active:
            continue

        # Get vehicles for this client
        client_id = driver.client_id
        vehicle_res = await db.exec(
            select(Vehicle).where(
                Vehicle.client_id == client_id,
                Vehicle.type == VehicleType.tractor,
            )
        )
        vehicles = vehicle_res.all()
        if not vehicles:
            continue

        # Assign to a vehicle based on driver ID
        vehicle = vehicles[driver.id % len(vehicles)]

        # Check if assignment already exists
        existing_assignment_res = await db.exec(
            select(VehicleAssignment).where(
                VehicleAssignment.vehicle_id == vehicle.id,
                VehicleAssignment.status == AssignmentStatus.active,
            )
        )
        if existing_assignment_res.one_or_none():
            continue

        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=client_id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=driver.date_of_hire or datetime.now(UTC),
        )
        db.add(assignment)
        count_assignments += 1

    logger.info("seed_vehicle_assignments_created", count=count_assignments)

    # 8. Create Client Activities
    count_activities = 0

    for client_name in [c["name"] for c in clients_data]:
        client = created_clients.get(client_name)
        if not client:
            continue

        # Activities
        activity_texts = [
            f"Driver onboarded to {client_name}",
            f"New vehicle assignment in {client_name}",
            f"Candidate application submitted to {client_name}",
            "Vehicle inspection completed",
            "Safety audit passed",
        ]

        for i, text in enumerate(activity_texts[:3]):
            activity = Activity(
                client_id=client.id,
                text=text,
                type="driver_event" if i < 2 else "candidate_event",
                category="operations",
                severity=AlertSeverity.info,
                actor_name="System",
                entity_type="driver",
            )
            db.add(activity)
            count_activities += 1

    logger.info("seed_activities_created", count=count_activities)

    # 9. Create Driver Applications (for active drivers + candidates)
    count_applications = 0
    all_seeded_drivers = list(created_drivers.values())

    for driver in all_seeded_drivers:
        # Check if application already exists
        existing_app_res = await db.exec(
            select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        if existing_app_res.one_or_none():
            continue

        is_active = driver.status == DriverStatus.active
        # Pipeline candidates need submitted consents + SSN for AccuSource / screening.
        is_hiring_candidate = driver.status in (
            DriverStatus.lead,
            DriverStatus.screening,
            DriverStatus.background_check,
            DriverStatus.offer,
            DriverStatus.onboarding,
        )
        app_submitted = is_active or is_hiring_candidate
        dob = date(1975 + (driver.id % 25), 1 + (driver.id % 12), 1 + (driver.id % 28))
        if driver.date_of_birth:
            dob = driver.date_of_birth

        application = DriverApplication(
            driver_id=driver.id,
            first_name=driver.first_name,
            middle_name="A" if driver.id % 3 == 0 else None,
            last_name=driver.last_name,
            date_of_birth=dob,
            email=driver.email,
            phone=driver.phone,
            preferred_contact_method="phone" if driver.id % 2 == 0 else "email",
            street_address=f"{100 + driver.id} Main St",
            city="Columbus" if is_hiring_candidate else "Springfield",
            state_province="OH" if is_hiring_candidate else "IL",
            zip_postal="43215" if is_hiring_candidate else "62704",
            country="US",
            license_number=driver.license_number or f"DL{2000000 + driver.id}",
            license_state=driver.license_state
            or ("OH" if is_hiring_candidate else "IL"),
            license_class=driver.license_class or "A",
            license_expiration=date.today() + timedelta(days=730),
            is_commercial_license=True,
            license_country="US",
            has_twic_card=driver.id % 4 == 0,
            is_current_license=True,
            dot_medical_expiration=date.today() + timedelta(days=365),
            medical_examiner_name=f"Dr. {LAST_NAMES[driver.id % len(LAST_NAMES)]}",
            has_cmv_disqualification=False,
            has_license_suspension=False,
            has_license_denial=False,
            has_dot_violations=False,
            has_drug_alcohol_program=False,
            was_in_military=driver.id % 5 == 0,
            highest_education="high_school" if driver.id % 3 != 0 else "associate",
            attended_other_school=False,
            attended_driving_school=driver.id % 3 == 0,
            had_previous_orientation=False,
            has_felony=False,
            has_misdemeanor=False,
            failed_drug_test=False,
            moving_violations_count=driver.id % 3,
            preventable_accidents_count=0,
            reckless_driving_conviction=False,
            has_prior_fmcsr_conviction=False,
            residence_3plus_years=True,
            fcra_consent=app_submitted,
            psp_consent=app_submitted,
            drug_alcohol_consent=app_submitted,
            electronic_signature_consent=app_submitted,
            clearinghouse_consent=app_submitted,
            signature_name=f"{driver.first_name} {driver.last_name}"
            if app_submitted
            else None,
            submitted_at=datetime.now(UTC) - timedelta(days=60)
            if app_submitted
            else None,
            submission_ip="192.168.1.100" if app_submitted else None,
        )
        db.add(application)
        await db.flush()
        # Encrypted SSN for AccuSource national ID / package 761.
        application.ssn_decrypted = f"{(100000000 + driver.id * 17) % 1000000000:09d}"
        if app_submitted:
            driver.application_status = ApplicationStatus.submitted
            driver.application_consent_status = ApplicationConsentStatus.submitted
            if not driver.date_of_birth:
                driver.date_of_birth = dob
            if not driver.license_number:
                driver.license_number = application.license_number
            if not driver.license_state:
                driver.license_state = application.license_state

        # 9a. Employment History (2 entries per application)
        for j in range(2):
            emp_name, emp_city, emp_state, emp_phone = EMPLOYERS[
                (driver.id + j) % len(EMPLOYERS)
            ]
            start = date.today() - timedelta(days=365 * (3 - j))
            end = date.today() - timedelta(days=365 * (2 - j)) if j < 1 else None
            emp = EmploymentHistory(
                driver_application_id=application.id,
                employer_name=emp_name,
                employer_phone=emp_phone,
                employer_city=emp_city,
                employer_state=emp_state,
                employer_country="US",
                position_held="OTR Driver" if j == 0 else "Regional Driver",
                start_date=start,
                end_date=end,
                is_current=j == 1,
                reason_for_leaving="Better opportunity" if j == 0 else None,
                subject_to_fmcsr=True,
                operated_cmv=True,
                may_contact_employer=True,
            )
            db.add(emp)

        # 9b. Address History (1 entry for drivers without 3+ years at current address)
        if not application.residence_3plus_years:
            addr = AddressHistory(
                driver_application_id=application.id,
                street_address=f"{200 + driver.id} Oak Ave",
                city="Columbus",
                state_province="OH",
                zip_postal="43215",
                country="US",
                from_date=date.today() - timedelta(days=1095),
                to_date=date.today() - timedelta(days=365),
            )
            db.add(addr)

        # 9c. Violations (some drivers have 1 violation)
        if driver.id % 7 == 0:
            violation = Violation(
                driver_application_id=application.id,
                violation_date=date.today() - timedelta(days=400),
                violation_type="Speeding",
                location="I-70 Mile Marker 120",
                state_province="MO",
                in_commercial_vehicle=True,
                penalty="Fine",
                fine_amount="250.00",
            )
            db.add(violation)

        # 9d. Accidents (some drivers have 1 accident)
        if driver.id % 11 == 0:
            accident = Accident(
                driver_application_id=application.id,
                accident_date=date.today() - timedelta(days=600),
                location="Highway 61",
                city="Memphis",
                state_province="TN",
                description="Minor rear-end collision in traffic",
                fatalities=0,
                injuries=0,
                hazmat_spill=False,
                preventable=False,
                vehicle_towed=False,
                in_commercial_vehicle=True,
                dot_recordable=False,
                ticketed=False,
            )
            db.add(accident)

        # 9e. Unemployment periods (some drivers have a gap)
        if driver.id % 9 == 0:
            gap = UnemploymentPeriod(
                driver_application_id=application.id,
                from_date=date.today() - timedelta(days=800),
                to_date=date.today() - timedelta(days=750),
                reason="Between jobs",
            )
            db.add(gap)

        count_applications += 1

    logger.info("seed_driver_applications_created", count=count_applications)

    # 10. Create Application Signatures (for submitted applications)
    count_signatures = 0
    submitted_apps_res = await db.exec(
        select(DriverApplication).where(DriverApplication.submitted_at.isnot(None))
    )
    submitted_apps = submitted_apps_res.all()

    for app in submitted_apps:
        existing_sig_res = await db.exec(
            select(ApplicationSignature).where(
                ApplicationSignature.driver_id == app.driver_id
            )
        )
        if existing_sig_res.one_or_none():
            continue

        sig = ApplicationSignature(
            driver_id=app.driver_id,
            signer_name=f"{app.first_name} {app.last_name}",
            signature_data="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
            ip_address="192.168.1.100",
            user_agent="Mozilla/5.0 (Fleetmule Seed Data)",
        )
        db.add(sig)
        count_signatures += 1

    logger.info("seed_application_signatures_created", count=count_signatures)

    # 11. Create Entity Documents (CDL, Medical Card, etc. for drivers and vehicles)
    count_documents = 0

    for driver in all_seeded_drivers[:40]:  # Documents for first 40 drivers
        for doc_type, _entity_type_str in DOCUMENT_TYPES[:4]:  # Driver docs only
            existing_doc_res = await db.exec(
                select(EntityDocument).where(
                    EntityDocument.entity_id == driver.id,
                    EntityDocument.entity_type == EntityType.driver,
                    EntityDocument.document_type == doc_type,
                )
            )
            if existing_doc_res.one_or_none():
                continue

            is_valid = driver.id % 5 != 0
            doc = EntityDocument(
                client_id=driver.client_id,
                entity_type=EntityType.driver,
                entity_id=driver.id,
                document_type=doc_type,
                status=DocumentStatus.valid
                if is_valid
                else DocumentStatus.pending_review,
                issue_date=datetime.now(UTC) - timedelta(days=180),
                expiry_date=datetime.now(UTC) + timedelta(days=545)
                if doc_type != "Drug Test Result"
                else None,
                notes=f"Seed data: {doc_type} for driver {driver.first_name} {driver.last_name}",
            )
            db.add(doc)
            await db.flush()

            # Add a file record for each document
            driver_s3_key = (
                f"clients/{driver.client_id}/driver/{driver.id}/"
                f"{doc_type.lower().replace(' ', '_')}.pdf"
            )
            doc_file = EntityDocumentFile(
                document_id=doc.id,
                s3_key=driver_s3_key,
                filename=f"{doc_type.lower().replace(' ', '_')}_{driver.id}.pdf",
                mime_type="application/pdf",
                size_bytes=len(_SEED_PLACEHOLDER_PDF),
                page_count=1 if doc_type != "MVR Report" else 3,
                is_primary=True,
            )
            db.add(doc_file)
            _upload_seed_placeholder(driver_s3_key)
            count_documents += 1

    # Vehicle documents
    vehicle_list_res = await db.exec(
        select(Vehicle).where(Vehicle.type == VehicleType.tractor).limit(20)
    )
    vehicle_list = vehicle_list_res.all()

    for vehicle in vehicle_list:
        for doc_type, _entity_type_str in DOCUMENT_TYPES[4:]:  # Vehicle docs only
            existing_vdoc_res = await db.exec(
                select(EntityDocument).where(
                    EntityDocument.entity_id == vehicle.id,
                    EntityDocument.entity_type == EntityType.vehicle,
                    EntityDocument.document_type == doc_type,
                )
            )
            if existing_vdoc_res.one_or_none():
                continue

            doc = EntityDocument(
                client_id=vehicle.client_id,
                entity_type=EntityType.vehicle,
                entity_id=vehicle.id,
                document_type=doc_type,
                status=DocumentStatus.valid,
                issue_date=datetime.now(UTC) - timedelta(days=90),
                expiry_date=datetime.now(UTC) + timedelta(days=275),
                notes=f"Seed data: {doc_type} for vehicle {vehicle.unit_number}",
            )
            db.add(doc)
            await db.flush()

            vehicle_s3_key = (
                f"clients/{vehicle.client_id}/vehicle/{vehicle.id}/"
                f"{doc_type.lower().replace(' ', '_')}.pdf"
            )
            doc_file = EntityDocumentFile(
                document_id=doc.id,
                s3_key=vehicle_s3_key,
                filename=f"{doc_type.lower().replace(' ', '_')}_{vehicle.unit_number}.pdf",
                mime_type="application/pdf",
                size_bytes=len(_SEED_PLACEHOLDER_PDF),
                page_count=1,
                is_primary=True,
            )
            db.add(doc_file)
            _upload_seed_placeholder(vehicle_s3_key)
            count_documents += 1

    logger.info("seed_entity_documents_created", count=count_documents)

    # 12. Create E-Sign Templates (3 per client)
    count_esign_templates = 0
    created_templates = {}

    for client_name in [c["name"] for c in clients_data]:
        client = created_clients.get(client_name)
        if not client:
            continue

        for tpl_name, tpl_category, tpl_desc in ESIGN_TEMPLATES_DATA:
            full_name = f"{tpl_name} - {client_name}"

            existing_tpl_res = await db.exec(
                select(EsignTemplate).where(
                    EsignTemplate.client_id == client.id,
                    EsignTemplate.name == full_name,
                )
            )
            if existing_tpl_res.one_or_none():
                continue

            template_s3_key = (
                f"seed/templates/{client.id}/{tpl_name.lower().replace(' ', '_')}.pdf"
            )
            template = EsignTemplate(
                client_id=client.id,
                name=full_name,
                description=tpl_desc,
                category=tpl_category,
                s3_key=template_s3_key,
                status=EsignStatus.active,
                fields_definition={
                    "fields": [
                        {
                            "id": "signature",
                            "type": "signature",
                            "page": 1,
                            "x": 100,
                            "y": 600,
                            "required": True,
                        },
                        {
                            "id": "date",
                            "type": "date",
                            "page": 1,
                            "x": 400,
                            "y": 600,
                            "required": True,
                        },
                    ]
                },
            )
            db.add(template)
            await db.flush()
            _upload_seed_placeholder(template_s3_key)
            created_templates[(client.id, tpl_category)] = template
            count_esign_templates += 1

    logger.info("seed_esign_templates_created", count=count_esign_templates)

    # 13. Create E-Sign Agreements, Signers, Events, and Artifacts
    count_agreements = 0
    count_signers = 0
    count_events = 0
    count_artifacts = 0

    # Create agreements for first 10 active drivers per client
    for client_name in [c["name"] for c in clients_data]:
        client = created_clients.get(client_name)
        if not client:
            continue

        # Get drivers for this client
        client_drivers_res = await db.exec(
            select(Driver)
            .where(
                Driver.client_id == client.id,
                Driver.status == DriverStatus.active,
            )
            .limit(10)
        )
        client_drivers = client_drivers_res.all()

        for i, driver in enumerate(client_drivers):
            # Use the onboarding template for this client
            template = created_templates.get((client.id, EsignCategory.onboarding))
            if not template:
                continue

            # Check if agreement already exists
            existing_agr_res = await db.exec(
                select(EsignAgreement).where(
                    EsignAgreement.entity_id == driver.id,
                    EsignAgreement.template_id == template.id,
                )
            )
            if existing_agr_res.one_or_none():
                continue

            # Mix of statuses: first 5 completed, next 3 partially signed, rest pending
            if i < 5:
                agr_status = EsignAgreementStatus.completed
            elif i < 8:
                agr_status = EsignAgreementStatus.partially_signed
            else:
                agr_status = EsignAgreementStatus.pending

            agreement = EsignAgreement(
                client_id=client.id,
                template_id=template.id,
                entity_type=EsignAgreementEntityType.driver,
                entity_id=driver.id,
                status=agr_status,
                completed_at=datetime.now(UTC) - timedelta(days=30)
                if agr_status == EsignAgreementStatus.completed
                else None,
            )
            db.add(agreement)
            await db.flush()
            count_agreements += 1

            # Add signer (the driver)
            signer_status = (
                EsignSignerStatus.signed
                if agr_status == EsignAgreementStatus.completed
                else EsignSignerStatus.pending
            )
            signer = EsignSigner(
                agreement_id=agreement.id,
                name=f"{driver.first_name} {driver.last_name}",
                email=driver.email,
                role=EsignSignerRole.signer,
                order=1,
                status=signer_status,
                signed_at=datetime.now(UTC) - timedelta(days=30)
                if signer_status == EsignSignerStatus.signed
                else None,
                ip_address="192.168.1.100"
                if signer_status == EsignSignerStatus.signed
                else None,
            )
            db.add(signer)
            count_signers += 1

            # Add events
            event_sent = EsignEvent(
                agreement_id=agreement.id,
                type=EsignEventType.email_sent,
                description=f"Agreement sent to {driver.email}",
            )
            db.add(event_sent)
            count_events += 1

            if agr_status in (
                EsignAgreementStatus.completed,
                EsignAgreementStatus.partially_signed,
            ):
                event_viewed = EsignEvent(
                    agreement_id=agreement.id,
                    type=EsignEventType.viewed,
                    description=f"Agreement viewed by {driver.first_name} {driver.last_name}",
                    ip_address="192.168.1.100",
                )
                db.add(event_viewed)
                count_events += 1

            if agr_status == EsignAgreementStatus.completed:
                event_signed = EsignEvent(
                    agreement_id=agreement.id,
                    type=EsignEventType.signed,
                    description=f"Agreement signed by {driver.first_name} {driver.last_name}",
                    ip_address="192.168.1.100",
                )
                db.add(event_signed)
                count_events += 1

                # Add artifact (final PDF)
                artifact_s3_key = (
                    f"clients/{agreement.client_id}/esign/"
                    f"{agreement.id}/signed_agreement.pdf"
                )
                artifact = EsignArtifact(
                    agreement_id=agreement.id,
                    type=EsignArtifactType.final_pdf,
                    s3_key=artifact_s3_key,
                    filename=f"signed_agreement_{agreement.id}.pdf",
                    size_bytes=len(_SEED_PLACEHOLDER_PDF),
                )
                db.add(artifact)
                _upload_seed_placeholder(artifact_s3_key)
                count_artifacts += 1

    logger.info("seed_esign_agreements_created", count=count_agreements)
    logger.info("seed_esign_signers_created", count=count_signers)
    logger.info("seed_esign_events_created", count=count_events)
    logger.info("seed_esign_artifacts_created", count=count_artifacts)

    await db.commit()
    logger.info("seed_data_complete")
