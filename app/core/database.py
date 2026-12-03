import asyncio
import logging
import os
from typing import AsyncGenerator
from urllib.parse import urlparse
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool
from app.core.config import settings

logger = logging.getLogger(__name__)

# Determine connection arguments based on database dialect & environment
db_url = settings.database_url_resolved
is_vercel = os.getenv("VERCEL") == "1" or bool(os.getenv("VERCEL")) or bool(os.getenv("AWS_LAMBDA_FUNCTION_NAME"))

engine_kwargs = {
    "echo": settings.DEBUG,
    "future": True,
}

if "sqlite" in db_url:
    engine_kwargs["connect_args"] = {"check_same_thread": False}
elif "postgresql" in db_url or "postgres" in db_url:
    parsed = urlparse(db_url)
    hostname = (parsed.hostname or "").lower()
    connect_args = {}
    # Non-localhost PostgreSQL (e.g. Neon, Supabase, AWS RDS) requires SSL
    if hostname not in ("localhost", "127.0.0.1", "::1", ""):
        connect_args["ssl"] = "require"
    if connect_args:
        engine_kwargs["connect_args"] = connect_args

# On Vercel / serverless functions, use NullPool to avoid reusing closed event-loop connections
if is_vercel:
    engine_kwargs["poolclass"] = NullPool
else:
    engine_kwargs["pool_pre_ping"] = True

# Create asynchronous SQLAlchemy engine
engine = create_async_engine(db_url, **engine_kwargs)

# Create session maker
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy models."""
    pass


# Lazy initialization tracking to guarantee DB readiness during serverless cold starts
_db_initialized: bool = False
_db_init_lock = asyncio.Lock()


async def ensure_db_initialized() -> None:
    """
    Ensure database tables and initial schema are provisioned.
    Thread-safe and async-safe for serverless cold starts.
    """
    global _db_initialized
    if _db_initialized:
        return

    async with _db_init_lock:
        if _db_initialized:
            return

        logger.info("Running lazy database initialization...")
        await init_db()

        # Check and auto-seed demo data & demo users if tables are empty
        try:
            from app.core.seed import seed_demo_data, seed_demo_users
            async with AsyncSessionLocal() as session:
                seeded_tickets = await seed_demo_data(session, force=False)
                if seeded_tickets > 0:
                    logger.info(f"Auto-seeded {seeded_tickets} demo tickets on lazy initialization.")
                seeded_users = await seed_demo_users(session)
                if seeded_users > 0:
                    logger.info(f"Auto-seeded {seeded_users} demo users on lazy initialization.")
        except Exception as seed_exc:
            logger.warning(f"Demo auto-seeding warning during lazy init: {seed_exc}")

        _db_initialized = True


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for providing an async database session per request."""
    await ensure_db_initialized()
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database tables."""
    import app.models.ticket  # noqa: F401
    import app.models.user  # noqa: F401

    sanitized_url = db_url.split("@")[-1] if "@" in db_url else db_url
    logger.info(f"Initializing database tables on {sanitized_url}...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialized successfully.")


async def close_db() -> None:
    """Dispose of the database engine on application shutdown."""
    logger.info("Closing database engine...")
    await engine.dispose()
    logger.info("Database engine closed.")
