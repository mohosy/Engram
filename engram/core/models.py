"""
Pydantic data models for Engram AI.

Every module imports from here. These define the data contracts
between perception, memory, and query systems.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Core Types
# ---------------------------------------------------------------------------

class Position3D(BaseModel):
    """A point in 3D space (map frame, meters)."""
    x: float
    y: float
    z: float

    def to_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def distance_to(self, other: Position3D) -> float:
        return (
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
            + (self.z - other.z) ** 2
        ) ** 0.5


class BoundingBox2D(BaseModel):
    """2D bounding box in pixel coordinates."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x_min + self.x_max) // 2, (self.y_min + self.y_max) // 2)

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min


# ---------------------------------------------------------------------------
# Detection (output of perception pipeline, before storage)
# ---------------------------------------------------------------------------

class Detection(BaseModel):
    """A single object detection from one frame."""
    label: str                          # e.g. "cup", "red_mug", "backpack"
    confidence: float                   # YOLO confidence 0-1
    bbox: BoundingBox2D                 # 2D bounding box in image
    position: Position3D                # 3D position in map frame
    embedding: list[float]              # CLIP embedding vector (512-d)
    robot_id: str = "default"
    timestamp: datetime = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# Object Memory (what gets stored in the database)
# ---------------------------------------------------------------------------

class ObjectMemory(BaseModel):
    """A persistent memory of an object in the physical world."""
    object_id: str = Field(default_factory=_new_id)
    label: str                          # semantic label
    position: Position3D                # 3D position in map frame
    confidence: float                   # average confidence across sightings
    embedding: list[float]              # CLIP embedding (latest)
    first_seen: datetime = Field(default_factory=_utc_now)
    last_seen: datetime = Field(default_factory=_utc_now)
    seen_count: int = 1                 # number of times detected
    robot_id: str = "default"           # which robot first saw it
    metadata: dict = Field(default_factory=dict)  # extensible

    def merge_detection(self, detection: Detection) -> None:
        """Update this memory with a new sighting of the same object."""
        # Running average of position
        n = self.seen_count
        self.position = Position3D(
            x=(self.position.x * n + detection.position.x) / (n + 1),
            y=(self.position.y * n + detection.position.y) / (n + 1),
            z=(self.position.z * n + detection.position.z) / (n + 1),
        )
        # Update confidence (weighted towards recent)
        self.confidence = 0.7 * detection.confidence + 0.3 * self.confidence
        # Update embedding to latest
        self.embedding = detection.embedding
        self.last_seen = detection.timestamp
        self.seen_count += 1


# ---------------------------------------------------------------------------
# Query / Response
# ---------------------------------------------------------------------------

class MemoryQuery(BaseModel):
    """A query to find objects in memory."""
    text: str                           # natural language, e.g. "red coffee mug"
    max_results: int = 5
    radius_meters: Optional[float] = None   # spatial constraint
    center: Optional[Position3D] = None     # center for radius search
    min_confidence: float = 0.0

class MemoryQueryResult(BaseModel):
    """Result of a memory query."""
    objects: list[ObjectMemory]
    query_text: str
    search_time_ms: float


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------

class SyncPayload(BaseModel):
    """Payload for edge-to-cloud sync."""
    robot_id: str
    objects: list[ObjectMemory]
    timestamp: datetime = Field(default_factory=_utc_now)

class SyncResponse(BaseModel):
    """Response from cloud after sync."""
    new_objects: list[ObjectMemory]      # objects from other robots
    merged_count: int                    # how many were merged/deduped
