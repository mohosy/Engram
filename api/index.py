"""
Vercel Serverless API for Engram Dashboard Demo.

Lightweight version that serves demo data without heavy ML dependencies.
For production, use the full FastAPI server with ChromaDB + CLIP.
"""

from __future__ import annotations

import json
import random
import time
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Engram AI Demo", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Demo data — realistic warehouse objects
# ---------------------------------------------------------------------------

DEMO_OBJECTS = [
    {"object_id": "obj_cup_1", "label": "cup", "x": -3.2, "y": 1.5, "z": 0.8, "confidence": 0.92, "seen_count": 4, "robot_id": "turtlebot_alpha"},
    {"object_id": "obj_bottle_1", "label": "bottle", "x": -3.5, "y": 1.5, "z": 0.8, "confidence": 0.88, "seen_count": 3, "robot_id": "turtlebot_alpha"},
    {"object_id": "obj_box_1", "label": "box", "x": -3.0, "y": 2.0, "z": 0.3, "confidence": 0.95, "seen_count": 6, "robot_id": "turtlebot_beta"},
    {"object_id": "obj_book_1", "label": "book", "x": -3.8, "y": 1.8, "z": 1.2, "confidence": 0.85, "seen_count": 2, "robot_id": "amr_gamma"},
    {"object_id": "obj_backpack_1", "label": "backpack", "x": 2.5, "y": 3.0, "z": 0.5, "confidence": 0.91, "seen_count": 3, "robot_id": "turtlebot_alpha"},
    {"object_id": "obj_laptop_1", "label": "laptop", "x": 2.8, "y": 3.2, "z": 0.9, "confidence": 0.94, "seen_count": 5, "robot_id": "turtlebot_beta"},
    {"object_id": "obj_keyboard_1", "label": "keyboard", "x": 2.7, "y": 3.1, "z": 0.85, "confidence": 0.89, "seen_count": 4, "robot_id": "turtlebot_beta"},
    {"object_id": "obj_monitor_1", "label": "monitor", "x": 0.5, "y": -1.0, "z": 0.75, "confidence": 0.96, "seen_count": 7, "robot_id": "turtlebot_alpha"},
    {"object_id": "obj_mouse_1", "label": "mouse", "x": 0.8, "y": -0.8, "z": 0.72, "confidence": 0.82, "seen_count": 2, "robot_id": "turtlebot_alpha"},
    {"object_id": "obj_cup_2", "label": "cup", "x": 0.3, "y": -1.2, "z": 0.73, "confidence": 0.87, "seen_count": 3, "robot_id": "amr_gamma"},
    {"object_id": "obj_fire_ext_1", "label": "fire extinguisher", "x": 4.0, "y": -3.5, "z": 0.4, "confidence": 0.97, "seen_count": 8, "robot_id": "turtlebot_alpha"},
    {"object_id": "obj_chair_1", "label": "chair", "x": 0.0, "y": -1.5, "z": 0.45, "confidence": 0.93, "seen_count": 5, "robot_id": "turtlebot_beta"},
    {"object_id": "obj_trash_1", "label": "trash can", "x": -1.5, "y": -3.0, "z": 0.35, "confidence": 0.90, "seen_count": 4, "robot_id": "amr_gamma"},
    {"object_id": "obj_forklift_1", "label": "forklift", "x": -4.0, "y": -4.0, "z": 0.0, "confidence": 0.98, "seen_count": 6, "robot_id": "turtlebot_beta"},
    {"object_id": "obj_pallet_1", "label": "pallet", "x": -3.5, "y": -4.5, "z": 0.0, "confidence": 0.91, "seen_count": 3, "robot_id": "amr_gamma"},
    {"object_id": "obj_vest_1", "label": "safety vest", "x": 3.5, "y": -2.0, "z": 1.0, "confidence": 0.86, "seen_count": 2, "robot_id": "turtlebot_alpha"},
]

DEMO_ROBOTS = [
    {"robot_id": "turtlebot_alpha", "site_id": "warehouse_a", "robot_type": "turtlebot3", "status": "active", "total_objects_contributed": 24, "last_sync_at": "2026-04-01T14:30:00"},
    {"robot_id": "turtlebot_beta", "site_id": "warehouse_a", "robot_type": "turtlebot3", "status": "active", "total_objects_contributed": 18, "last_sync_at": "2026-04-01T14:25:00"},
    {"robot_id": "amr_gamma", "site_id": "warehouse_a", "robot_type": "amr_custom", "status": "active", "total_objects_contributed": 12, "last_sync_at": "2026-04-01T14:20:00"},
]

DEMO_SYNC_LOG = [
    {"robot_id": "turtlebot_alpha", "site_id": "warehouse_a", "sync_type": "upload", "objects_uploaded": 7, "objects_downloaded": 0, "objects_merged": 2, "new_objects": 5, "timestamp": "2026-04-01T14:30:00"},
    {"robot_id": "turtlebot_alpha", "site_id": "warehouse_a", "sync_type": "download", "objects_uploaded": 0, "objects_downloaded": 9, "objects_merged": 0, "new_objects": 0, "timestamp": "2026-04-01T14:30:01"},
    {"robot_id": "turtlebot_beta", "site_id": "warehouse_a", "sync_type": "upload", "objects_uploaded": 6, "objects_downloaded": 0, "objects_merged": 3, "new_objects": 3, "timestamp": "2026-04-01T14:25:00"},
    {"robot_id": "turtlebot_beta", "site_id": "warehouse_a", "sync_type": "download", "objects_uploaded": 0, "objects_downloaded": 10, "objects_merged": 0, "new_objects": 0, "timestamp": "2026-04-01T14:25:01"},
    {"robot_id": "amr_gamma", "site_id": "warehouse_a", "sync_type": "upload", "objects_uploaded": 5, "objects_downloaded": 0, "objects_merged": 1, "new_objects": 4, "timestamp": "2026-04-01T14:20:00"},
    {"robot_id": "amr_gamma", "site_id": "warehouse_a", "sync_type": "download", "objects_uploaded": 0, "objects_downloaded": 11, "objects_merged": 0, "new_objects": 0, "timestamp": "2026-04-01T14:20:01"},
]

# Semantic similarity hints for demo search
SEMANTIC_MAP = {
    "drink": ["cup", "bottle"],
    "beverage": ["cup", "bottle"],
    "coffee": ["cup"],
    "water": ["bottle"],
    "computer": ["laptop", "monitor", "keyboard", "mouse"],
    "desk": ["monitor", "keyboard", "mouse", "laptop"],
    "electronics": ["laptop", "monitor", "keyboard", "mouse"],
    "bag": ["backpack"],
    "storage": ["box", "pallet", "trash can"],
    "container": ["box", "cup", "bottle", "trash can"],
    "safety": ["fire extinguisher", "safety vest"],
    "emergency": ["fire extinguisher"],
    "vehicle": ["forklift"],
    "furniture": ["chair"],
    "reading": ["book"],
    "shelf": ["book", "box", "cup", "bottle"],
    "red": ["cup", "fire extinguisher"],
    "heavy": ["forklift", "pallet"],
    "wearable": ["backpack", "safety vest"],
}


def _semantic_search(query: str) -> list[dict]:
    """Simple semantic search using keyword matching."""
    query_lower = query.lower().strip()

    # Direct label match first
    direct = [o for o in DEMO_OBJECTS if query_lower in o["label"].lower()]
    if direct:
        return direct

    # Semantic expansion
    matched_labels = set()
    for keyword, labels in SEMANTIC_MAP.items():
        if keyword in query_lower or query_lower in keyword:
            matched_labels.update(labels)

    if matched_labels:
        return [o for o in DEMO_OBJECTS if o["label"] in matched_labels]

    # Fallback: partial match on any word
    words = query_lower.split()
    results = []
    for obj in DEMO_OBJECTS:
        for word in words:
            if word in obj["label"].lower():
                results.append(obj)
                break
    return results if results else DEMO_OBJECTS[:5]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0", "mode": "demo"}


@app.get("/api/stats")
async def get_stats():
    labels = sorted(set(o["label"] for o in DEMO_OBJECTS))
    return {"total_objects": len(DEMO_OBJECTS), "labels": labels}


@app.get("/api/objects")
async def list_objects():
    return DEMO_OBJECTS


class QueryRequest(BaseModel):
    text: str
    max_results: int = 20
    radius_meters: Optional[float] = None
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    center_z: Optional[float] = None
    min_confidence: float = 0.0


@app.post("/api/query")
async def query_memory(req: QueryRequest):
    results = _semantic_search(req.text)

    # Apply confidence filter
    results = [o for o in results if o["confidence"] >= req.min_confidence]

    # Apply spatial filter if provided
    if req.center_x is not None and req.center_y is not None and req.radius_meters is not None:
        filtered = []
        for o in results:
            dist = ((o["x"] - req.center_x)**2 + (o["y"] - req.center_y)**2 + (o.get("z", 0) - (req.center_z or 0))**2) ** 0.5
            if dist <= req.radius_meters:
                filtered.append(o)
        results = filtered

    return results[:req.max_results]


@app.get("/api/cloud/fleet/robots")
async def fleet_robots():
    return DEMO_ROBOTS


@app.get("/api/cloud/fleet/stats")
async def fleet_stats():
    labels = sorted(set(o["label"] for o in DEMO_OBJECTS))
    return {
        "total_robots": len(DEMO_ROBOTS),
        "total_objects": len(DEMO_OBJECTS),
        "total_syncs": len(DEMO_SYNC_LOG),
        "sites": ["warehouse_a"],
        "labels": labels,
    }


@app.get("/api/cloud/fleet/objects")
async def fleet_objects():
    return DEMO_OBJECTS


@app.get("/api/cloud/fleet/sync-history")
async def sync_history():
    return DEMO_SYNC_LOG
