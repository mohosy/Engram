"""
Engram Cloud Sync Server

Central hub for fleet memory synchronization.
Robots push their local memories here when they dock,
and pull down memories discovered by other robots.

This is the "hive mind" — the reason a robot that's never
been to Warehouse B already knows where the fire extinguisher is,
because another robot saw it yesterday.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from cloud.models import (
    Base,
    ObjectMemoryRecord,
    RobotRecord,
    SyncLogRecord,
    create_tables,
    get_engine,
    get_session,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class ObjectPayload(BaseModel):
    """An object memory sent by a robot during sync."""
    object_id: str
    label: str
    pos_x: float
    pos_y: float
    pos_z: float
    confidence: float = 0.0
    seen_count: int = 1
    embedding: list[float] = []
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None


class SyncUploadRequest(BaseModel):
    """Request from a robot uploading its memories."""
    robot_id: str
    site_id: str = "default"
    objects: list[ObjectPayload]


class SyncUploadResponse(BaseModel):
    """Response after processing an upload."""
    accepted: int          # objects accepted into DB
    merged: int            # objects merged with existing
    new: int               # brand new objects
    total_fleet_objects: int  # total objects in this site


class SyncDownloadResponse(BaseModel):
    """Response when a robot downloads fleet memories."""
    objects: list[ObjectPayload]
    total: int
    site_id: str


class RobotInfo(BaseModel):
    robot_id: str
    site_id: str
    robot_type: str = "unknown"
    last_sync_at: Optional[str] = None
    total_objects_contributed: int = 0
    status: str = "active"


class FleetStatsResponse(BaseModel):
    total_robots: int
    total_objects: int
    total_syncs: int
    sites: list[str]
    labels: list[str]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

DEDUP_RADIUS = 0.5  # meters — same as edge dedup

_engine = None
_session_factory = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine, _session_factory
    _engine = get_engine()
    create_tables(_engine)
    from sqlalchemy.orm import sessionmaker
    _session_factory = sessionmaker(bind=_engine)
    logger.info("Cloud Sync Server started. Database ready.")
    yield


app = FastAPI(
    title="Engram Cloud Sync",
    description="Fleet memory synchronization server for Engram AI",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auth + rate limiting (enabled via ENGRAM_AUTH_ENABLED=true)
try:
    from engram.api.auth import AuthMiddleware, admin_router
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_router)
except ImportError:
    pass  # Cloud can run standalone without engram package


def _get_db():
    session = _session_factory()
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "service": "engram-cloud-sync", "version": "0.1.0"}


# ---------------------------------------------------------------------------
# Sync Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/sync/upload", response_model=SyncUploadResponse)
async def sync_upload(request: SyncUploadRequest):
    """
    Robot uploads its local memories to the cloud.
    Called when the robot docks to charge.

    Deduplicates against existing fleet memories:
    - Same label within 0.5m = merge (update position, confidence, count)
    - Otherwise = new object
    """
    db = _session_factory()
    try:
        new_count = 0
        merged_count = 0

        for obj in request.objects:
            # Check for existing nearby object with same label in this site
            existing = _find_nearby_object(db, obj, request.site_id)

            if existing:
                # Merge
                _merge_object(existing, obj)
                merged_count += 1
            else:
                # New object
                record = ObjectMemoryRecord(
                    object_id=obj.object_id,
                    label=obj.label,
                    pos_x=obj.pos_x,
                    pos_y=obj.pos_y,
                    pos_z=obj.pos_z,
                    confidence=obj.confidence,
                    seen_count=obj.seen_count,
                    robot_id=request.robot_id,
                    site_id=request.site_id,
                    embedding_json=json.dumps(obj.embedding) if obj.embedding else None,
                    first_seen=obj.first_seen,
                    last_seen=obj.last_seen,
                )
                db.add(record)
                new_count += 1

        # Update robot record
        _update_robot(db, request.robot_id, request.site_id, len(request.objects))

        # Log the sync
        sync_log = SyncLogRecord(
            robot_id=request.robot_id,
            site_id=request.site_id,
            sync_type="upload",
            objects_uploaded=len(request.objects),
            objects_merged=merged_count,
            new_objects=new_count,
        )
        db.add(sync_log)
        db.commit()

        total = db.query(ObjectMemoryRecord).filter_by(site_id=request.site_id).count()

        logger.info(
            f"Sync upload from {request.robot_id}: "
            f"{new_count} new, {merged_count} merged, {total} total"
        )

        return SyncUploadResponse(
            accepted=len(request.objects),
            merged=merged_count,
            new=new_count,
            total_fleet_objects=total,
        )
    finally:
        db.close()


@app.get("/api/sync/download", response_model=SyncDownloadResponse)
async def sync_download(
    robot_id: str,
    site_id: str = "default",
    exclude_robot: bool = True,
):
    """
    Robot downloads fleet memories from the cloud.
    By default excludes the requesting robot's own objects
    (it already has those locally).
    """
    db = _session_factory()
    try:
        query = db.query(ObjectMemoryRecord).filter_by(site_id=site_id)

        if exclude_robot:
            query = query.filter(ObjectMemoryRecord.robot_id != robot_id)

        records = query.all()

        objects = [
            ObjectPayload(
                object_id=r.object_id,
                label=r.label,
                pos_x=r.pos_x,
                pos_y=r.pos_y,
                pos_z=r.pos_z,
                confidence=r.confidence,
                seen_count=r.seen_count,
                embedding=json.loads(r.embedding_json) if r.embedding_json else [],
                first_seen=str(r.first_seen) if r.first_seen else None,
                last_seen=str(r.last_seen) if r.last_seen else None,
            )
            for r in records
        ]

        # Log the download
        sync_log = SyncLogRecord(
            robot_id=robot_id,
            site_id=site_id,
            sync_type="download",
            objects_downloaded=len(objects),
        )
        db.add(sync_log)
        db.commit()

        return SyncDownloadResponse(
            objects=objects,
            total=len(objects),
            site_id=site_id,
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Fleet Management Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/fleet/robots", response_model=list[RobotInfo])
async def list_robots(site_id: Optional[str] = None):
    """List all robots in the fleet."""
    db = _session_factory()
    try:
        query = db.query(RobotRecord)
        if site_id:
            query = query.filter_by(site_id=site_id)
        robots = query.all()
        return [
            RobotInfo(
                robot_id=r.robot_id,
                site_id=r.site_id,
                robot_type=r.robot_type,
                last_sync_at=str(r.last_sync_at) if r.last_sync_at else None,
                total_objects_contributed=r.total_objects_contributed,
                status=r.status,
            )
            for r in robots
        ]
    finally:
        db.close()


@app.get("/api/fleet/stats", response_model=FleetStatsResponse)
async def fleet_stats():
    """Get fleet-wide statistics."""
    db = _session_factory()
    try:
        total_robots = db.query(RobotRecord).count()
        total_objects = db.query(ObjectMemoryRecord).count()
        total_syncs = db.query(SyncLogRecord).count()

        sites = [
            r[0] for r in db.query(ObjectMemoryRecord.site_id).distinct().all()
        ]
        labels = [
            r[0] for r in db.query(ObjectMemoryRecord.label).distinct().all()
        ]

        return FleetStatsResponse(
            total_robots=total_robots,
            total_objects=total_objects,
            total_syncs=total_syncs,
            sites=sorted(sites),
            labels=sorted(labels),
        )
    finally:
        db.close()


@app.get("/api/fleet/objects")
async def list_objects(
    site_id: str = "default",
    label: Optional[str] = None,
    limit: int = Query(default=100, le=1000),
):
    """List all remembered objects at a site."""
    db = _session_factory()
    try:
        query = db.query(ObjectMemoryRecord).filter_by(site_id=site_id)
        if label:
            query = query.filter(ObjectMemoryRecord.label.ilike(f"%{label}%"))
        records = query.limit(limit).all()
        return [
            {
                "object_id": r.object_id,
                "label": r.label,
                "position": {"x": r.pos_x, "y": r.pos_y, "z": r.pos_z},
                "confidence": r.confidence,
                "seen_count": r.seen_count,
                "robot_id": r.robot_id,
                "first_seen": str(r.first_seen),
                "last_seen": str(r.last_seen),
            }
            for r in records
        ]
    finally:
        db.close()


@app.get("/api/fleet/sync-history")
async def sync_history(robot_id: Optional[str] = None, limit: int = 50):
    """View sync audit log."""
    db = _session_factory()
    try:
        query = db.query(SyncLogRecord).order_by(SyncLogRecord.timestamp.desc())
        if robot_id:
            query = query.filter_by(robot_id=robot_id)
        logs = query.limit(limit).all()
        return [
            {
                "robot_id": l.robot_id,
                "site_id": l.site_id,
                "sync_type": l.sync_type,
                "objects_uploaded": l.objects_uploaded,
                "objects_downloaded": l.objects_downloaded,
                "objects_merged": l.objects_merged,
                "new_objects": l.new_objects,
                "timestamp": str(l.timestamp),
            }
            for l in logs
        ]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_nearby_object(
    db, obj: ObjectPayload, site_id: str
) -> Optional[ObjectMemoryRecord]:
    """Find existing object with same label within dedup radius."""
    candidates = (
        db.query(ObjectMemoryRecord)
        .filter_by(site_id=site_id, label=obj.label)
        .all()
    )
    for candidate in candidates:
        dist = (
            (candidate.pos_x - obj.pos_x) ** 2
            + (candidate.pos_y - obj.pos_y) ** 2
            + (candidate.pos_z - obj.pos_z) ** 2
        ) ** 0.5
        if dist < DEDUP_RADIUS:
            return candidate
    return None


def _merge_object(existing: ObjectMemoryRecord, new: ObjectPayload):
    """Merge a new detection into an existing record."""
    n = existing.seen_count
    # Running average of position
    existing.pos_x = (existing.pos_x * n + new.pos_x) / (n + 1)
    existing.pos_y = (existing.pos_y * n + new.pos_y) / (n + 1)
    existing.pos_z = (existing.pos_z * n + new.pos_z) / (n + 1)
    # Weighted confidence
    existing.confidence = 0.7 * new.confidence + 0.3 * existing.confidence
    existing.seen_count += new.seen_count
    existing.last_seen = datetime.now(timezone.utc)
    if new.embedding:
        existing.embedding_json = json.dumps(new.embedding)


def _update_robot(db, robot_id: str, site_id: str, objects_count: int):
    """Update or create robot record."""
    robot = db.query(RobotRecord).filter_by(robot_id=robot_id).first()
    if robot:
        robot.last_sync_at = datetime.now(timezone.utc)
        robot.total_objects_contributed += objects_count
    else:
        robot = RobotRecord(
            robot_id=robot_id,
            site_id=site_id,
            last_sync_at=datetime.now(timezone.utc),
            total_objects_contributed=objects_count,
        )
        db.add(robot)
