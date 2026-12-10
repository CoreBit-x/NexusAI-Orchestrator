from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings


def create_engine_for_backend() -> AsyncEngine:
    """Create an async SQLAlchemy engine tuned for either PostgreSQL or SQLite."""
    if settings.db_backend == "postgres":
        return create_async_engine(
            settings.database_url,
            echo=False,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
        )

    return create_async_engine(
        settings.database_url,
        echo=False,
        connect_args={"check_same_thread": False},
    )


engine: AsyncEngine = create_engine_for_backend()

# expire_on_commit=False prevents lazy-load IO errors (MissingGreenlet) after async commits
async_session_factory = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Declarative base class for all ORM models."""

    pass


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped async database session with automatic rollback on failure."""
    async with async_session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


SessionDep = Annotated[AsyncSession, Depends(get_db_session)]
