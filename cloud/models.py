"""
Cloud Sync Server — Database Models

SQLAlchemy models for the central fleet memory database.
Uses pgvector for CLIP embedding similarity search.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# pgvector support
try:
    from pgvector.sqlalchemy import Vector

    HAS_PGVECTOR = True
except ImportError:
    HAS_PGVECTOR = False


class Base(DeclarativeBase):
    pass


class ObjectMemoryRecord(Base):
    """
    A remembered object in the fleet's shared knowledge graph.

    Each row represents one distinct physical object that one or more
    robots have seen. Deduplication happens at the API layer.
    """

    __tablename__ = "object_memories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    object_id = Column(String(64), unique=True, nullable=False, index=True)
    label = Column(String(128), nullable=False, index=True)

    # 3D position in the site's map frame
    pos_x = Column(Float, nullable=False)
    pos_y = Column(Float, nullable=False)
    pos_z = Column(Float, nullable=False)

    confidence = Column(Float, nullable=False, default=0.0)
    seen_count = Column(Integer, nullable=False, default=1)

    # Which robot first discovered this object
    robot_id = Column(String(64), nullable=False, index=True)

    # Which site/facility this belongs to (multi-tenant)
    site_id = Column(String(64), nullable=False, default="default", index=True)

    # CLIP embedding stored as JSON string
    # (upgrade to pgvector Column(Vector(512)) for production PostgreSQL)
    embedding_json = Column(Text, nullable=True)

    first_seen = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_seen = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def __repr__(self):
        return (
            f"<ObjectMemoryRecord(object_id={self.object_id}, "
            f"label={self.label}, robot={self.robot_id})>"
        )


class RobotRecord(Base):
    """
    A registered robot in the fleet.
    Tracks sync state and metadata.
    """

    __tablename__ = "robots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    robot_id = Column(String(64), unique=True, nullable=False, index=True)
    site_id = Column(String(64), nullable=False, default="default", index=True)
    robot_type = Column(String(64), default="unknown")  # e.g., "turtlebot3", "AMR"
    last_sync_at = Column(DateTime, nullable=True)
    total_objects_contributed = Column(Integer, default=0)
    status = Column(String(32), default="active")  # active, offline, maintenance
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def __repr__(self):
        return f"<RobotRecord(robot_id={self.robot_id}, site={self.site_id})>"


class SyncLogRecord(Base):
    """
    Audit log of every sync event.
    Important for debugging and for the dashboard.
    """

    __tablename__ = "sync_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    robot_id = Column(String(64), nullable=False, index=True)
    site_id = Column(String(64), nullable=False, default="default")
    sync_type = Column(String(32), nullable=False)  # "upload", "download"
    objects_uploaded = Column(Integer, default=0)
    objects_downloaded = Column(Integer, default=0)
    objects_merged = Column(Integer, default=0)
    new_objects = Column(Integer, default=0)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def __repr__(self):
        return (
            f"<SyncLogRecord(robot={self.robot_id}, type={self.sync_type}, "
            f"uploaded={self.objects_uploaded})>"
        )


# ---------------------------------------------------------------------------
# Database initialization
# ---------------------------------------------------------------------------

def get_engine(database_url: str = "sqlite:///./engram_cloud.db"):
    """Create SQLAlchemy engine. Defaults to SQLite for dev/testing."""
    return create_engine(database_url, echo=False)


def create_tables(engine):
    """Create all tables."""
    Base.metadata.create_all(engine)


def get_session(engine) -> Session:
    """Create a new database session."""
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()
