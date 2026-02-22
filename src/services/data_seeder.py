import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import get_password_hash
from src.db.models.client import Client, UserClientMembership
from src.db.models.driver import Driver, DriverStatus, DriverType
from src.db.models.user import User, UserRole
from src.services.rbac_service import seed_rbac, sync_user_role

logger = structlog.get_logger()


async def seed_dev_data(db: AsyncSession) -> None:
    """
    Seeds the database with initial development data (Users, Clients, Drivers).
    Idempotent: checks if entities exist before creating.
    """
    logger.info("seed_data_start")

    # Ensure RBAC roles/permissions exist first
    await seed_rbac(db)

    # 1. Create Users
    users_data = [
        {
            "email": "admin@localhost.com",
            "first_name": "SuperAdmin",
            "last_name": "Localhost",
            "role": UserRole.super_admin,
            "password": "admin123admin",
        },
        {
            "email": "super@fleetmule.com",
            "first_name": "Super",
            "last_name": "Admin",
            "role": UserRole.super_admin,
            "password": "super123",
        },
        {
            "email": "admin@fleetmule.com",
            "first_name": "System",
            "last_name": "Admin",
            "role": UserRole.admin,
            "password": "admin123",
        },
        {
            "email": "manager@example.com",
            "first_name": "Mike",
            "last_name": "Manager",
            "role": UserRole.manager,
            "password": "manager123",
        },
        {
            "email": "recruiter@example.com",
            "first_name": "Rachel",
            "last_name": "Recruiter",
            "role": UserRole.recruiter,
            "password": "recruiter123",
        },
        {
            "email": "client@example.com",
            "first_name": "Chris",
            "last_name": "Client",
            "role": UserRole.client,
            "password": "client123",
        },
        {
            "email": "dev@fleetmule.com",
            "first_name": "Dev",
            "last_name": "User",
            "role": UserRole.super_admin,
            "password": "dev123",
        },
    ]

    created_users = {}

    # First, fetch existing users to avoid re-creation
    existing_users_res = await db.execute(
        select(User).where(User.email.in_([u["email"] for u in users_data]))
    )
    existing_users = {u.email: u for u in existing_users_res.scalars().all()}

    for user_data in users_data:
        email = user_data["email"]
        if email in existing_users:
            created_users[email] = existing_users[email]
            logger.info("seed_user_exists", email=email)
            continue

        password = user_data.pop("password")
        user = User(
            **user_data,
            hashed_password=get_password_hash(password),
            is_active=True,
        )
        db.add(user)
        # We need to flush to get the ID for sync_user_role
        await db.flush()
        await db.refresh(user)

        # assign RBAC role
        await sync_user_role(db, user.id, user.role.value)

        created_users[email] = user
        logger.info("seed_user_created", email=user.email, role=user.role)

    # 2. Create Clients
    clients_data = [
        {
            "name": "Acme Logistics",
            "usdot_number": "1234567",
            "mc_number": "MC123456",
            "address": "123 Main St",
            "city": "Springfield",
            "state": "IL",
            "zip_code": "62704",
            "driver_count": 5,
        },
        {
            "name": "FastTrack Transport",
            "usdot_number": "7654321",
            "mc_number": "MC654321",
            "address": "456 Oak Ave",
            "city": "Columbus",
            "state": "OH",
            "zip_code": "43215",
            "driver_count": 3,
        },
    ]

    created_clients = {}

    existing_clients_res = await db.execute(
        select(Client).where(Client.name.in_([c["name"] for c in clients_data]))
    )
    existing_clients = {c.name: c for c in existing_clients_res.scalars().all()}

    for client_data in clients_data:
        name = client_data["name"]
        if name in existing_clients:
            created_clients[name] = existing_clients[name]
            logger.info("seed_client_exists", name=name)
            continue

        client = Client(**client_data)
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
    ]

    count_memberships = 0
    for email, client_name, scope in memberships:
        user: User = created_users.get(email)
        client = created_clients.get(client_name)
        if not user or not client:
            continue

        # Check existence
        exists_res = await db.execute(
            select(UserClientMembership).where(
                UserClientMembership.user_id == str(user.id),
                UserClientMembership.client_id == client.id,
            )
        )
        if exists_res.scalar_one_or_none():
            continue

        membership = UserClientMembership(
            user_id=user.id,
            client_id=client.id,
            access_scope=scope,
        )
        db.add(membership)
        count_memberships += 1

    logger.info("seed_memberships_created", count=count_memberships)

    # 4. Create Drivers
    check_emails = []
    drivers_data = []  # Prepare data

    raw_drivers = [
        ("John", "Doe", "Acme Logistics"),
        ("Jane", "Smith", "Acme Logistics"),
        ("Bob", "Johnson", "Acme Logistics"),
        ("Alice", "Williams", "Acme Logistics"),
        ("Charlie", "Brown", "Acme Logistics"),
        ("David", "Miller", "FastTrack Transport"),
        ("Eva", "Davis", "FastTrack Transport"),
        ("Frank", "Garcia", "FastTrack Transport"),
    ]

    for first, last, client_name in raw_drivers:
        email = f"{first.lower()}.{last.lower()}@example.com"
        drivers_data.append(
            {"first": first, "last": last, "email": email, "client": client_name}
        )
        check_emails.append(email)

    existing_drivers_res = await db.execute(
        select(Driver).where(Driver.email.in_(check_emails))
    )
    existing_drivers = {d.email: d for d in existing_drivers_res.scalars().all()}

    count_drivers = 0
    for d in drivers_data:
        if d["email"] in existing_drivers:
            continue

        client: Client = created_clients.get(d["client"])
        if not client:
            continue

        driver = Driver(
            first_name=d["first"],
            last_name=d["last"],
            client_id=client.id,
            status=DriverStatus.active,
            driver_type=DriverType.company,
            email=d["email"],
            phone="555-0100",
        )
        db.add(driver)
        count_drivers += 1

    logger.info("seed_drivers_created", count=count_drivers)

    await db.commit()
    logger.info("seed_data_complete")
