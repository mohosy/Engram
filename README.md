# Engram AI

> **Live Demo: [engram-ai-virid.vercel.app](https://engram-ai-virid.vercel.app)**

**The Hippocampus for Embodied AI**

Engram is a spatial memory engine that gives robot fleets persistent, shared knowledge of the physical world. Robots forget their environments the moment a task ends. Engram fixes that.

## What It Does

- **Environment Memory** — Robots build a continuous 3D semantic map that understands the *meaning* of a space. A robot can ask "where is the diagnostic tablet?" and navigate straight to it using memory alone.
- **Fleet Sync** — When a robot docks, its memories upload to the cloud. Every other robot in the fleet instantly knows what it learned. One robot spots a hallway closure, the entire fleet reroutes.
- **Semantic Search** — Powered by CLIP embeddings. Query with natural language — "red coffee mug" finds an object labeled "cup" because it understands they're semantically similar.

## Architecture

```
Robot Sensors ──> Perception (YOLOv8 + CLIP) ──> Memory Store (ChromaDB)
                                                        │
                                                   Cloud Sync
                                                        │
                                              Fleet Knowledge Graph
                                              (SQLAlchemy + pgvector)
```

**Core Engine** (`engram/core/`) — Pure Python, no ROS dependency. Testable and reusable anywhere.

| Module | Purpose |
|--------|---------|
| `models.py` | Data contracts — ObjectMemory, Detection, Query |
| `semantic_labeler.py` | YOLOv8 detection + CLIP embeddings + depth-to-3D |
| `memory_store.py` | ChromaDB-backed persistent storage with dedup |
| `spatial_index.py` | KD-tree for fast 3D proximity queries |

**ROS2 Nodes** (`engram/ros2/`) — Thin wrappers connecting sensors to the core engine.

**Cloud Sync** (`cloud/`) — FastAPI server for fleet memory synchronization with multi-site support.

**REST API + Dashboard** (`engram/api/`) — HTTP interface for non-ROS integrations, plus a built-in 3D developer dashboard.

## Quick Start

### Run Tests (no ROS/Docker needed)

```bash
pip install pydantic scipy chromadb numpy opencv-python pytest fastapi uvicorn httpx sqlalchemy
python -m pytest tests/ -v
```

### Run the Dashboard + REST API

```bash
python -m uvicorn engram.api.server:app --host 0.0.0.0 --port 8000
# Dashboard:  http://localhost:8000
# API Docs:   http://localhost:8000/docs
```

### Seed Demo Data

```bash
# With both servers running:
python scripts/seed_demo_data.py
```

### Run the Cloud Sync Server

```bash
python -m uvicorn cloud.server:app --host 0.0.0.0 --port 8001
# Visit http://localhost:8001/docs
```

### Run with ROS2 + Gazebo (Docker)

```bash
# Requires Docker + XQuartz (macOS)
./scripts/run_demo.sh
```

## API Endpoints

### Edge Memory API (port 8000)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | **Developer Dashboard** — 3D memory viewer |
| `/api/query` | POST | Search memory by natural language |
| `/api/objects` | GET | List all remembered objects |
| `/api/stats` | GET | Memory statistics |
| `/api/cloud/fleet/*` | GET | Proxy to cloud sync server |
| `/api/admin/keys/*` | POST/GET | API key management (admin) |
| `/health` | GET | Health check |

### Cloud Sync API (port 8001)
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/sync/upload` | POST | Robot uploads memories to cloud |
| `/api/sync/download` | GET | Robot downloads fleet memories |
| `/api/fleet/robots` | GET | List all robots in fleet |
| `/api/fleet/stats` | GET | Fleet-wide statistics |
| `/api/fleet/objects` | GET | List all objects at a site |
| `/api/fleet/sync-history` | GET | Sync audit log |

## Security

Engram supports **API key authentication** and **rate limiting** for production deployments:

```bash
# Enable auth
export ENGRAM_AUTH_ENABLED=true
export ENGRAM_ADMIN_KEY=your-admin-secret
export ENGRAM_RATE_LIMIT=60  # requests per minute per key

# Generate API keys for customers
curl -X POST "http://localhost:8000/api/admin/keys/generate?name=warehouse-alpha&customer_id=acme-corp" \
     -H "X-Admin-Key: your-admin-secret"

# Use API key in requests
curl http://localhost:8000/api/objects -H "X-API-Key: engram_..."
```

Features:
- SHA-256 hashed key storage (raw keys never stored)
- Per-key rate limiting with sliding window
- Usage tracking for billing
- Key revocation
- Public paths (`/`, `/health`, `/docs`) always accessible

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8 (ultralytics) |
| Semantic Embeddings | CLIP (open-clip-torch) |
| Edge Memory | ChromaDB (embedded) |
| Spatial Queries | scipy KD-tree |
| Cloud Database | SQLAlchemy (SQLite dev / PostgreSQL + pgvector prod) |
| API | FastAPI |
| Robot Integration | ROS2 Humble |
| SLAM | RTAB-Map |
| Navigation | Nav2 |
| Simulation | Gazebo + TurtleBot3 |

## Project Structure

```
engram/
  core/                 # Pure Python memory engine (no ROS)
  ros2/                 # ROS2 node wrappers
  api/                  # REST API (FastAPI)
cloud/                  # Cloud sync server
simulation/             # Gazebo warehouse world
engram_bringup/         # ROS2 launch files + config
docker/                 # Development containers
tests/                  # 73 tests, all passing
scripts/                # Convenience scripts
```

## License

Proprietary
