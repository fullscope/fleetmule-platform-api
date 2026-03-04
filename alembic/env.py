import asyncio
from logging.config import fileConfig

from sqlalchemy import DateTime, Enum, pool
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Import all SQLModel models so autogenerate picks them up
from sqlmodel import SQLModel  # noqa: E402

# TODO: later: import each models manually
from src.db.models import *  # noqa: E402, F403
from src.settings import get_settings  # noqa: E402

settings = get_settings()

target_metadata = SQLModel.metadata

# Set the sqlalchemy.url from application settings
config.set_main_option("sqlalchemy.url", settings.DATABASE_URL)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


# TODO: refactor: remove or keep
def _compare_type(context, inspected_column, metadata_column, inspected_type, metadata_type):
    """Skip Enum↔VARCHAR mismatches on SQLite (it stores enums as text)."""
    if isinstance(metadata_type, Enum):
        return False
    return None  # fall back to default comparison


def _render_item(type_, obj, autogen_context):
    """Force all DateTime columns to use timezone=True for PostgreSQL compat."""
    if type_ == "type" and isinstance(obj, DateTime):
        return "sa.DateTime(timezone=True)"
    return False  # fall back to default rendering


# TODO: refactor: remove or keep
def do_run_migrations(connection):
    """Helper that configures the context and runs migrations."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,
        compare_type=_compare_type,
        render_item=_render_item,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Run migrations in 'online' mode using an async engine.

    In this scenario we need to create an async Engine
    and associate a connection with the context.
    """
    connectable = create_async_engine(
        config.get_main_option("sqlalchemy.url"),
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
