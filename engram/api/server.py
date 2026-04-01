"""
FastAPI server for the Engram memory API.

This is the REST interface that non-ROS integrations
and the developer dashboard use to access robot memory.

Serves both the API endpoints and the web dashboard.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from engram.api.auth import AuthMiddleware, admin_router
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

CLOUD_SYNC_URL = os.environ.get("ENGRAM_CLOUD_URL", "http://localhost:8001")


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

# CORS for dashboard development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auth + rate limiting (enabled via ENGRAM_AUTH_ENABLED=true)
app.add_middleware(AuthMiddleware)

# Admin routes for API key management
app.include_router(admin_router)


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
# Dashboard
# ---------------------------------------------------------------------------

DASHBOARD_PATH = Path(__file__).parent / "dashboard.html"


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the developer dashboard."""
    if DASHBOARD_PATH.exists():
        return HTMLResponse(content=DASHBOARD_PATH.read_text(), status_code=200)
    return HTMLResponse(
        content="<h1>Dashboard not found</h1><p>Visit /docs for API docs.</p>",
        status_code=200,
    )


# ---------------------------------------------------------------------------
# Core API Endpoints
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
# Cloud Proxy Endpoints
# Forwards requests to the Cloud Sync Server so the dashboard
# can show fleet data without CORS issues.
# ---------------------------------------------------------------------------

@app.get("/api/cloud/fleet/robots")
async def proxy_fleet_robots():
    return await _proxy_cloud("/api/fleet/robots")


@app.get("/api/cloud/fleet/stats")
async def proxy_fleet_stats():
    return await _proxy_cloud("/api/fleet/stats")


@app.get("/api/cloud/fleet/objects")
async def proxy_fleet_objects(request: Request):
    params = dict(request.query_params)
    return await _proxy_cloud("/api/fleet/objects", params=params)


@app.get("/api/cloud/fleet/sync-history")
async def proxy_sync_history(request: Request):
    params = dict(request.query_params)
    return await _proxy_cloud("/api/fleet/sync-history", params=params)


async def _proxy_cloud(path: str, params: dict = None):
    """Forward a GET request to the cloud sync server."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{CLOUD_SYNC_URL}{path}", params=params)
            return resp.json()
    except Exception:
        raise HTTPException(
            status_code=502,
            detail=f"Cloud sync server not available at {CLOUD_SYNC_URL}",
        )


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
