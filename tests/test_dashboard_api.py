"""Tests for the Dashboard API endpoints and cloud proxy."""

import tempfile
from unittest.mock import AsyncMock, patch, MagicMock

import pytest
from fastapi.testclient import TestClient

import engram.api.server as server_module
from engram.api.server import app
from engram.core.memory_store import MemoryStore
from engram.core.models import ObjectMemory, Position3D
from engram.core.spatial_index import SpatialIndex


@pytest.fixture(autouse=True)
def setup_api(tmp_path):
    """Initialize the API with a fresh temp store."""
    store = MemoryStore(persist_dir=str(tmp_path / "test_memory"))
    server_module._store = store
    server_module._spatial = SpatialIndex()
    server_module._labeler = MagicMock()
    server_module._labeler.encode_text.return_value = [0.1] * 512
    yield store


@pytest.fixture
def client():
    return TestClient(app)


def _seed_objects(store, count=3):
    """Add test objects to the memory store."""
    objects = []
    labels = ["cup", "bottle", "backpack", "keyboard", "monitor"]
    for i in range(count):
        obj = ObjectMemory(
            object_id=f"obj_{i}",
            label=labels[i % len(labels)],
            position=Position3D(x=float(i), y=float(i * 2), z=0.5),
            confidence=0.8 + i * 0.05,
            seen_count=i + 1,
            robot_id=f"robot_{i % 2}",
            embedding=[0.1] * 512,
        )
        store.store_object(obj)  # Use store_object, not store_detection
        objects.append(obj)
    return objects


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

class TestDashboard:
    def test_dashboard_serves_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "ENGRAM" in resp.text
        assert "Fleet Memory Dashboard" in resp.text

    def test_dashboard_has_three_js(self, client):
        resp = client.get("/")
        assert "three.min.js" in resp.text

    def test_dashboard_has_search(self, client):
        resp = client.get("/")
        assert "search-input" in resp.text
        assert "Semantic search" in resp.text


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------

class TestCoreAPI:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_stats_empty(self, client):
        resp = client.get("/api/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_objects"] == 0
        assert data["labels"] == []

    def test_stats_with_objects(self, client, setup_api):
        _seed_objects(setup_api, 3)
        resp = client.get("/api/stats")
        data = resp.json()
        assert data["total_objects"] == 3
        assert "cup" in data["labels"]
        assert "bottle" in data["labels"]

    def test_list_objects_empty(self, client):
        resp = client.get("/api/objects")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_objects(self, client, setup_api):
        _seed_objects(setup_api, 2)
        resp = client.get("/api/objects")
        data = resp.json()
        assert len(data) == 2
        assert data[0]["label"] == "cup"
        assert data[0]["object_id"] == "obj_0"
        assert "x" in data[0]
        assert "y" in data[0]
        assert "z" in data[0]

    def test_query_memory(self, client, setup_api):
        _seed_objects(setup_api, 3)
        resp = client.post("/api/query", json={"text": "cup", "max_results": 5})
        assert resp.status_code == 200
        data = resp.json()
        # Should return results (ChromaDB semantic search)
        assert isinstance(data, list)

    def test_query_with_spatial_filter(self, client, setup_api):
        _seed_objects(setup_api, 3)
        resp = client.post("/api/query", json={
            "text": "cup",
            "max_results": 5,
            "center_x": 0.0,
            "center_y": 0.0,
            "center_z": 0.0,
            "radius_meters": 2.0,
        })
        assert resp.status_code == 200

    def test_sync_memories(self, client):
        payload = {
            "robot_id": "remote_robot",
            "objects": [
                {
                    "object_id": "remote_obj_1",
                    "label": "fire_extinguisher",
                    "position": {"x": 5.0, "y": 3.0, "z": 1.0},
                    "confidence": 0.95,
                    "seen_count": 2,
                    "robot_id": "remote_robot",
                    "embedding": [0.2] * 512,
                }
            ],
        }
        resp = client.post("/api/sync", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["merged"] == 1
        assert data["total"] == 1


# ---------------------------------------------------------------------------
# Cloud Proxy
# ---------------------------------------------------------------------------

class TestCloudProxy:
    @patch("engram.api.server.httpx.AsyncClient")
    def test_proxy_fleet_robots(self, mock_client_cls, client):
        mock_resp = MagicMock()
        mock_resp.json.return_value = [
            {"robot_id": "robot_1", "site_id": "warehouse_a",
             "robot_type": "turtlebot3", "status": "active",
             "total_objects_contributed": 5, "last_sync_at": None}
        ]
        mock_instance = AsyncMock()
        mock_instance.get.return_value = mock_resp
        mock_instance.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_instance.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_instance

        resp = client.get("/api/cloud/fleet/robots")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["robot_id"] == "robot_1"

    @patch("engram.api.server.httpx.AsyncClient")
    def test_proxy_fleet_stats(self, mock_client_cls, client):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "total_robots": 3,
            "total_objects": 42,
            "total_syncs": 15,
            "sites": ["warehouse_a"],
            "labels": ["cup", "bottle"],
        }
        mock_instance = AsyncMock()
        mock_instance.get.return_value = mock_resp
        mock_instance.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_instance.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_instance

        resp = client.get("/api/cloud/fleet/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_robots"] == 3
        assert data["total_objects"] == 42

    @patch("engram.api.server.httpx.AsyncClient")
    def test_proxy_sync_history(self, mock_client_cls, client):
        mock_resp = MagicMock()
        mock_resp.json.return_value = [
            {"robot_id": "robot_1", "sync_type": "upload",
             "objects_uploaded": 5, "timestamp": "2025-01-01T00:00:00"}
        ]
        mock_instance = AsyncMock()
        mock_instance.get.return_value = mock_resp
        mock_instance.__aenter__ = AsyncMock(return_value=mock_instance)
        mock_instance.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_instance

        resp = client.get("/api/cloud/fleet/sync-history")
        assert resp.status_code == 200

    def test_proxy_fails_gracefully(self, client):
        """When cloud server is down, proxy returns 502."""
        # No mock — will actually try to connect and fail
        server_module.CLOUD_SYNC_URL = "http://localhost:99999"
        resp = client.get("/api/cloud/fleet/robots")
        assert resp.status_code == 502
        server_module.CLOUD_SYNC_URL = "http://localhost:8001"  # Reset
