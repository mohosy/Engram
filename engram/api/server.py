"""
FastAPI server for the Engram memory API.

This is the REST interface that non-ROS integrations
and the developer dashboard use to access robot memory.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from engram.core.memory_store import MemoryStore
from engram.core.models import MemoryQuery, ObjectMemory, Position3D, SyncPayload
from engram.core.semantic_labeler import SemanticLabeler
from engram.core.spatial_index import SpatialIndex


# ---------------------------------------------------------------------------
# Global state (initialized on startup)
# ---------------------------------------------------------------------------

_store: Optional[MemoryStore] = None
_labeler: Optional[SemanticLabeler] = None
_spatial: Optional[SpatialIndex] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store, _labeler, _spatial
    _store = MemoryStore()
    _labeler = SemanticLabeler()
    _spatial = SpatialIndex()
    _spatial.rebuild(_store.get_all_objects())
    yield


app = FastAPI(
    title="Engram AI",
    description="Spatial memory engine for robot fleets",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request/Response schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    text: str
    max_results: int = 5
    radius_meters: Optional[float] = None
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    center_z: Optional[float] = None
    min_confidence: float = 0.0


class ObjectResponse(BaseModel):
    object_id: str
    label: str
    x: float
    y: float
    z: float
    confidence: float
    seen_count: int
    robot_id: str


class StatsResponse(BaseModel):
    total_objects: int
    labels: list[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    objects = _store.get_all_objects()
    labels = sorted(set(obj.label for obj in objects))
    return StatsResponse(total_objects=len(objects), labels=labels)


@app.get("/api/objects", response_model=list[ObjectResponse])
async def list_objects():
    objects = _store.get_all_objects()
    return [_to_response(obj) for obj in objects]


@app.post("/api/query", response_model=list[ObjectResponse])
async def query_memory(req: QueryRequest):
    center = None
    if req.center_x is not None and req.center_y is not None and req.center_z is not None:
        center = Position3D(x=req.center_x, y=req.center_y, z=req.center_z)

    query = MemoryQuery(
        text=req.text,
        max_results=req.max_results,
        radius_meters=req.radius_meters,
        center=center,
        min_confidence=req.min_confidence,
    )

    # Generate CLIP text embedding for semantic search
    text_embedding = _labeler.encode_text(req.text)

    result = _store.query(query, text_embedding=text_embedding)
    return [_to_response(obj) for obj in result.objects]


@app.post("/api/sync")
async def sync_memories(payload: SyncPayload):
    new_count = _store.merge_remote_objects(payload.objects)
    _spatial.rebuild(_store.get_all_objects())
    return {"merged": new_count, "total": _store.get_object_count()}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_response(obj: ObjectMemory) -> ObjectResponse:
    return ObjectResponse(
        object_id=obj.object_id,
        label=obj.label,
        x=obj.position.x,
        y=obj.position.y,
        z=obj.position.z,
        confidence=obj.confidence,
        seen_count=obj.seen_count,
        robot_id=obj.robot_id,
    )
